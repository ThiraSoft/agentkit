package main

// agentkit init writes the Markdown file of a new agent: it asks the
// agent's name and its provider, picked from a list, and writes <name>.md
// in ~/.config/agentkit with those two filled in and every other field
// commented out at its default value, ready to be edited.

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/term"
)

// initProvider is a provider the selector offers, with what its template
// says of it.
type initProvider struct {
	name    string
	label   string
	baseURL string // its default; "" when it has none
	apiKey  string // the variable it reads its key from, "" for none
}

var initProviders = []initProvider{
	{"anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"},
	{"openai", "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"},
	{"gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"},
	{"mistral", "Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"},
	{"ollama", "Ollama (local)", "http://localhost:11434", ""},
	{"llamacpp", "llama.cpp server (local)", "http://localhost:8080/v1", ""},
	{"openai-compat", "OpenAI-compatible server (vLLM, golem…)", "", ""},
}

// runInit is agentkit init [-provider p] [name].
func runInit(args []string, in io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("init", flag.ContinueOnError)
	fs.SetOutput(out)
	provider := fs.String("provider", "", "the provider, instead of picking it from the list")
	fs.Usage = func() {
		fmt.Fprint(out, "usage: agentkit init [-provider p] [name]\n\nWrites <name>.md, a new agent's config, in ~/.config/agentkit ($XDG_CONFIG_HOME/agentkit), where agentkit -config <name> finds it.\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 1 {
		return errors.New("init takes one name")
	}
	f, isFile := in.(*os.File)
	tty := isFile && term.IsTerminal(int(f.Fd()))
	lines := bufio.NewReader(in)

	name := fs.Arg(0)
	if name == "" {
		if !tty {
			return errors.New("init: give the agent's name")
		}
		fmt.Fprint(out, "Name of the agent: ")
		line, err := lines.ReadString('\n')
		if err != nil && line == "" {
			return errors.New("init: no name given")
		}
		name = strings.TrimSpace(line)
	}
	if err := checkAgentName(name); err != nil {
		return err
	}
	dir, err := agentsDir()
	if err != nil {
		return fmt.Errorf("init: %w", err)
	}
	path := filepath.Join(dir, name+".md")
	if _, err := os.Stat(path); err == nil {
		return fmt.Errorf("init: %s exists already", path)
	}

	var p initProvider
	switch {
	case *provider != "":
		i := slices.IndexFunc(initProviders, func(p initProvider) bool { return p.name == *provider })
		if i < 0 {
			return fmt.Errorf("init: unknown provider %q", *provider)
		}
		p = initProviders[i]
	case tty:
		i, err := selectProvider(f, out)
		if err != nil {
			return err
		}
		p = initProviders[i]
	default:
		return errors.New("init: give -provider when stdin is not a terminal")
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(path, []byte(agentTemplate(name, p)), 0o644); err != nil {
		return err
	}
	fmt.Fprintf(out, "%s written: set its model, then agentkit -config %s\n", path, name)
	return nil
}

// checkAgentName accepts a name that makes a file name of its own.
func checkAgentName(name string) error {
	switch {
	case name == "":
		return errors.New("init: the name is empty")
	case strings.ContainsAny(name, `/\`) || name == "." || name == "..":
		return fmt.Errorf("init: %q is not a name", name)
	}
	return nil
}

// selectProvider shows the providers and lets up, down (or k, j) and enter
// pick one, on the terminal f put in raw mode meanwhile.
func selectProvider(f *os.File, out io.Writer) (int, error) {
	old, err := term.MakeRaw(int(f.Fd()))
	if err != nil {
		return 0, err
	}
	defer term.Restore(int(f.Fd()), old)
	fmt.Fprint(out, "Provider (↑ ↓, enter; q cancels):\r\n")
	s := &selector{n: len(initProviders), out: out}
	s.draw(false)
	buf := make([]byte, 16)
	var pending []byte
	for {
		n, err := f.Read(buf)
		if err != nil {
			return 0, err
		}
		// An arrow may come in two reads: its start waits for the rest.
		data := append(pending, buf[:n]...)
		pending = nil
		for _, cut := range []string{"\x1b[", "\x1bO", "\x1b"} {
			if bytes.HasSuffix(data, []byte(cut)) {
				data, pending = data[:len(data)-len(cut)], []byte(cut)
				break
			}
		}
		done, cancel := s.keys(data)
		switch {
		case cancel:
			fmt.Fprint(out, "\r\n")
			return 0, errors.New("init: cancelled")
		case done:
			return s.at, nil
		}
	}
}

// selector is the list's state: at is the line picked.
type selector struct {
	n, at int
	out   io.Writer
}

// keys reads one burst of input, which may hold several keys (a fast
// typist, a paste): arrows or j, k move, enter picks, ctrl+c or q cancel.
// Escape alone does not: it starts the arrows, and may come apart from
// them.
func (s *selector) keys(b []byte) (done, cancel bool) {
	moved := false
	for len(b) > 0 {
		switch {
		case bytes.HasPrefix(b, []byte("\x1b[A")), bytes.HasPrefix(b, []byte("\x1bOA")):
			s.at, b, moved = (s.at+s.n-1)%s.n, b[3:], true
		case bytes.HasPrefix(b, []byte("\x1b[B")), bytes.HasPrefix(b, []byte("\x1bOB")):
			s.at, b, moved = (s.at+1)%s.n, b[3:], true
		case b[0] == 'k':
			s.at, b, moved = (s.at+s.n-1)%s.n, b[1:], true
		case b[0] == 'j':
			s.at, b, moved = (s.at+1)%s.n, b[1:], true
		case b[0] == '\r' || b[0] == '\n':
			s.draw(true)
			return true, false
		case b[0] == 3 || b[0] == 'q':
			return false, true
		case b[0] == 0x1b && len(b) >= 3 && b[1] == '[':
			b = b[3:] // another arrow: ignored
		default:
			b = b[1:]
		}
	}
	if moved {
		s.draw(true)
	}
	return false, false
}

// draw writes the list, over the previous one when again.
func (s *selector) draw(again bool) {
	if again {
		fmt.Fprintf(s.out, "\x1b[%dA", s.n)
	}
	for i, p := range initProviders {
		mark := "  "
		if i == s.at {
			mark = "\x1b[1m› "
		}
		fmt.Fprintf(s.out, "\r\x1b[K%s%-14s %s\x1b[0m\r\n", mark, p.name, p.label)
	}
}

// agentTemplate is the file of agent name on provider p: the provider set,
// the model to fill in, every other field commented out at its default.
func agentTemplate(name string, p initProvider) string {
	var b strings.Builder
	b.WriteString("---\n")
	fmt.Fprintf(&b, "provider: %s\n", p.name)
	b.WriteString("model: \"\"                # the model's name\n")
	switch {
	case p.baseURL != "":
		fmt.Fprintf(&b, "# baseURL: %s\n", p.baseURL)
	default:
		b.WriteString("# baseURL: http://localhost:8000/v1   # required by this provider\n")
	}
	if p.apiKey != "" {
		fmt.Fprintf(&b, "# apiKey: ${%s}   # the default\n", p.apiKey)
	} else {
		b.WriteString("# apiKey: \"\"\n")
	}
	b.WriteString(`# tools: [read_file, write_file, edit_file, list_dir, grep, bash]   # none by default
# mcp:                        # none by default
#   - name: files
#     transport: stdio        # stdio, sse or streamable
#     command: files-mcp --root /tmp
# maxSteps: 20                # model calls in one turn
# maxToolResult: 32768        # bytes of a tool's result sent to the model
# maxTokens: 0                # 0: the provider's limit
# timeout: 600                # seconds one model call may take
# temperature: 0.7            # unset: the provider's
# promptCache: false
# dropReasoning: false        # do not send the model's reasoning back
# thinking: true              # unset: the provider's
# workdir: ~/src/project      # where the built-in tools work; unset: here
# responseSchema: {}          # a JSON schema the answer must follow
# extraBody: {}               # raw fields added to each request
---

`)
	fmt.Fprintf(&b, "You are %s.\n", name)
	return b.String()
}
