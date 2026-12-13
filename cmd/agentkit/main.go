// Command agentkit talks with a model and its MCP tools in the terminal.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

// version is set at release time by goreleaser.
var version = "dev"

const usageText = `usage: agentkit [flags]
       agentkit init [-provider p] [name]   writes a new agent's config, ~/.config/agentkit/<name>.md
       agentkit mcp -config file [flags]    serves the agent as an MCP tool

Talk with a model and its tools, one line at a time. ` + help + `.
Ctrl-C cuts the answer under way, and leaves at the prompt. On a terminal,
the line being typed stays at the bottom: ` + ttyHelp + `.

With -p, send one message, print the answer and leave: stdout gets the last
message alone, stderr the errors, and -v shows there what came before. The
exit code is 1 when the turn failed or was cut.

The conversation is kept as it goes, one JSON line per message, in a file
under ~/.agentkit/projects ($AGENTKIT_HOME), or in the file -session names;
-continue takes up the last one of the working directory, -resume <id> the
one of that id, and -session the file's if it exists.

`

func main() {
	if len(os.Args) > 1 && os.Args[1] == "init" {
		if err := runInit(os.Args[2:], os.Stdin, os.Stdout); err != nil {
			if !errors.Is(err, flag.ErrHelp) {
				fmt.Fprintln(os.Stderr, "agentkit:", err)
			}
			os.Exit(2)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "mcp" {
		if err := runMCP(os.Args[2:], os.Stderr); err != nil {
			if !errors.Is(err, flag.ErrHelp) {
				if msg := err.Error(); strings.HasPrefix(msg, "agentkit: ") {
					fmt.Fprintln(os.Stderr, msg)
				} else {
					fmt.Fprintln(os.Stderr, "agentkit:", msg)
				}
			}
			os.Exit(2)
		}
		return
	}
	config := flag.String("config", "", "the agent's file (JSON or Markdown, as agentkit.LoadConfig reads it), or its name, looked for in the working directory then in ~/.config/agentkit")
	provider := flag.String("provider", "", "without -config: openai, gemini, anthropic, mistral, ollama, llamacpp or openai-compat")
	model := flag.String("model", "", "without -config: the model")
	baseURL := flag.String("base-url", "", "without -config: the provider's base URL")
	system := flag.String("system", "", "the system prompt, else the config's, else a helpful assistant's")
	prompt := flag.String("p", "", "send this message, print the answer and leave; - reads it from stdin")
	session := flag.String("session", "", "a JSON lines file the conversation is read from and written to")
	cont := flag.Bool("continue", false, "take up the last conversation of the working directory")
	resume := flag.String("resume", "", "take up the conversation of this session id")
	verbose := flag.Bool("v", false, "with -p, show on stderr what the model writes on the way and its tool calls")
	compact := flag.Bool("compact", false, "show the tool calls as one line counting them, not one line each; the session file keeps the detail")
	workdir := flag.String("workdir", "", "the directory the built-in tools work in, instead of the config's")
	lineMode := flag.Bool("line", false, "on a terminal, read one line at a time, typing nothing while the agent works, as when stdin is not a terminal")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Usage = func() {
		fmt.Fprint(flag.CommandLine.Output(), usageText)
		flag.PrintDefaults()
	}
	flag.Parse()
	if *showVersion {
		fmt.Println(version)
		return
	}
	cfg, err := loadConfig(*config, *provider, *model, *baseURL)
	if err != nil {
		// LoadConfig's errors name agentkit already.
		if msg := err.Error(); strings.HasPrefix(msg, "agentkit: ") {
			fmt.Fprintln(os.Stderr, msg)
		} else {
			fmt.Fprintln(os.Stderr, "agentkit:", msg)
		}
		os.Exit(2)
	}
	if *workdir != "" {
		cfg.Workdir = *workdir
	}
	if n := btoi(*session != "") + btoi(*cont) + btoi(*resume != ""); n > 1 {
		fmt.Fprintln(os.Stderr, "agentkit: -session, -continue and -resume exclude each other")
		os.Exit(2)
	}
	sess, history, err := startSession(cfg.Workdir, *session, *cont, *resume)
	if err != nil {
		fmt.Fprintln(os.Stderr, "agentkit:", err)
		os.Exit(2)
	}
	message := *prompt
	if message == "-" {
		raw, err := io.ReadAll(os.Stdin)
		if err != nil {
			fmt.Fprintln(os.Stderr, "agentkit:", err)
			os.Exit(2)
		}
		message = string(raw)
	}
	if *prompt != "" && strings.TrimSpace(message) == "" {
		fmt.Fprintln(os.Stderr, "agentkit: -p gives an empty message")
		os.Exit(2)
	}
	ctx := context.Background()
	agent, err := agentkit.New(ctx, cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	// leave ends the process: the terminal's status record and the pid
	// file go with it.
	var r *repl
	var restoreTerm func() // set while the terminal is raw
	var termMu sync.Mutex
	untty := func() {
		termMu.Lock()
		defer termMu.Unlock()
		if restoreTerm != nil {
			restoreTerm()
			restoreTerm = nil
		}
	}
	leave := func(code int) {
		untty()
		agent.Close()
		if r != nil {
			r.clearStatus()
		}
		if sess != nil {
			os.Remove(sess.pidFile(os.Getpid()))
		}
		os.Exit(code)
	}

	// Ctrl-C cuts the turn under way, or leaves when there is none.
	var mu sync.Mutex
	var cancelTurn context.CancelFunc
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	// A closed terminal (SIGHUP) or a kill (SIGTERM) leaves too, with the
	// pid file taken away: left behind, it would name the session of
	// whatever process gets that pid next.
	hangups := make(chan os.Signal, 1)
	signal.Notify(hangups, syscall.SIGHUP, syscall.SIGTERM)
	go func() {
		sig := <-hangups
		code := 128 + int(sig.(syscall.Signal))
		untty()
		// The background jobs are in groups of their own, out of the
		// signal's reach: Close kills them, given a few seconds.
		closed := make(chan struct{})
		go func() {
			agent.Close()
			close(closed)
		}()
		select {
		case <-closed:
		case <-time.After(5 * time.Second):
		}
		if sess != nil {
			os.Remove(sess.pidFile(os.Getpid()))
		}
		os.Exit(code)
	}()
	go func() {
		for range interrupts {
			mu.Lock()
			cancel := cancelTurn
			mu.Unlock()
			if cancel == nil {
				fmt.Println()
				leave(0)
			}
			cancel()
		}
	}()

	// A session taken up keeps the system prompt it began with.
	var conv *agentkit.Conversation
	if len(history) > 0 {
		conv = agent.NewConversation(history[0].Content, history[1:]...)
	} else {
		conv = agent.NewConversation(systemPrompt(*system, agent.System()))
	}
	r = &repl{
		agent:   agent,
		conv:    conv,
		out:     os.Stdout,
		errOut:  os.Stderr,
		compact: *compact,
		tty:     isTerminal(os.Stderr),
		turnCtx: func() (context.Context, context.CancelFunc) {
			turnCtx, cancel := context.WithCancel(ctx)
			mu.Lock()
			cancelTurn = cancel
			mu.Unlock()
			return turnCtx, func() {
				mu.Lock()
				cancelTurn = nil
				mu.Unlock()
				cancel()
			}
		},
	}
	if sess != nil {
		r.sess, r.mustSave, r.pid = sess, *session != "", os.Getpid()
		r.announce()
	}
	if r.tty {
		r.status = os.Stderr
	}
	if *prompt != "" {
		r.final, r.verbose = true, *verbose
		if !r.send(message) {
			leave(1)
		}
		leave(0)
	}
	if !*lineMode && isTerminal(os.Stdin) && isTerminal(os.Stdout) && os.Getenv("TERM") != "dumb" {
		err := runTerminal(r, func(restore func()) {
			termMu.Lock()
			restoreTerm = restore
			termMu.Unlock()
		})
		untty()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			leave(1)
		}
		leave(0)
	}
	if err := r.run(os.Stdin); err != nil {
		fmt.Fprintln(os.Stderr, err)
		leave(1)
	}
	leave(0)
}

// startSession opens the session the flags name, in the working directory
// workdir (the process's if empty). Without -session, a session that cannot
// be opened under the agentkit directory is no reason not to run: there is
// none then, and the history is empty.
func startSession(workdir, path string, cont bool, resume string) (*session, []llm.Message, error) {
	cwd := workdir
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(cwd); err == nil {
		cwd = abs
	}
	home, err := agentkitHome()
	if err != nil {
		if path != "" || cont || resume != "" {
			return nil, nil, err
		}
		return nil, nil, nil
	}
	return openSession(home, cwd, path, cont, resume)
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// systemPrompt is the flag's prompt, else the config's, else a default.
func systemPrompt(flag, config string) string {
	switch {
	case flag != "":
		return flag
	case config != "":
		return config
	}
	return "You are a helpful assistant."
}

// loadConfig reads the -config file, or builds a Config from the flags.
func loadConfig(path, provider, model, baseURL string) (agentkit.Config, error) {
	if path != "" {
		if provider != "" || model != "" || baseURL != "" {
			return agentkit.Config{}, errors.New("-config excludes -provider, -model and -base-url")
		}
		file, err := findConfig(path)
		if err != nil {
			return agentkit.Config{}, err
		}
		return agentkit.LoadConfig(file)
	}
	if provider == "" {
		return agentkit.Config{}, errors.New("give -config, or -provider and -model")
	}
	return agentkit.Config{Provider: provider, Model: model, BaseURL: baseURL}, nil
}
