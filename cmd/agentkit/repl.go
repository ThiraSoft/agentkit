package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

const help = "/reset clears the history, /usage shows the tokens spent, /tools lists the tools, /quit leaves"

// repl reads lines and sends each to conv, the answer streamed to out and
// the tool calls and the rest to errOut. turnCtx gives the context of each
// turn, so that main can cut one on Ctrl-C.
type repl struct {
	agent   *agentkit.Agent
	conv    *agentkit.Conversation
	out     io.Writer
	errOut  io.Writer
	usage   llm.Usage
	turnCtx func() (context.Context, context.CancelFunc)
	// sess, when set, keeps the history as it grows and after each /reset;
	// mustSave makes a failure to keep it a failed turn (a file given with
	// -session), else it is only reported. pid, when set, is announced in
	// the agentkit directory along with the session.
	sess     *session
	mustSave bool
	pid      int
	// status, when set, gets the Program Status Protocol reports (OSC
	// 7501) that tell a terminal what agentkit is doing.
	status io.Writer
	tokens string // the size of the conversation, for the reports
	// final prints on out only the last message of the turn, the answer,
	// and what came before it nowhere: what -p does. verbose sends that to
	// errOut instead.
	final, verbose bool
	// compact counts the tool calls on one line instead of a line each
	// (-compact); tty says the trace goes to a terminal, where the line is
	// rewritten in place.
	compact, tty bool
	// onQueued, when set, is told of each queued message as it goes to
	// the model; unsent gets what the last turn took and did not send.
	onQueued func(text string)
	unsent   []string
}

// run reads in until it ends or a line says /quit.
func (r *repl) run(in io.Reader) error {
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	r.report("idle", "", "")
	for {
		fmt.Fprint(r.out, "> ")
		if !sc.Scan() {
			fmt.Fprintln(r.out)
			return sc.Err()
		}
		line := strings.TrimSpace(sc.Text())
		if quit := r.command(line); quit {
			return nil
		}
	}
}

// command does what line says, a slash command or a message to send, and
// tells whether it says to leave.
func (r *repl) command(line string) (quit bool) {
	switch line {
	case "":
	case "/quit", "/exit":
		return true
	case "/help":
		fmt.Fprintln(r.errOut, help)
	case "/reset":
		r.conv.Reset()
		r.usage = llm.Usage{}
		if r.sess != nil {
			r.sess.reset()
			r.announce()
		}
		r.keep(r.conv.Messages())
		fmt.Fprintln(r.errOut, "(history cleared)")
	case "/usage":
		u := r.usage
		fmt.Fprintf(r.errOut, "input %d, output %d, cache read %d, cache write %d\n",
			u.InputTokens, u.OutputTokens, u.CacheReadTokens, u.CacheWriteTokens)
	case "/tools":
		tools := r.agent.Tools()
		if len(tools) == 0 {
			fmt.Fprintln(r.errOut, "(no tools)")
		} else {
			fmt.Fprintln(r.errOut, strings.Join(tools, "\n"))
		}
	default:
		r.send(r.withNotices(line))
	}
	return false
}

// withNotices puts before line the notices of the agent's tools that came
// since the last turn, background jobs that ended.
func (r *repl) withNotices(line string) string {
	var parts []string
	for {
		select {
		case n := <-r.agent.Notifications():
			fmt.Fprintln(r.errOut, "["+n.Summary+"]")
			parts = append(parts, n.Text)
		default:
			return strings.Join(append(parts, line), "\n\n")
		}
	}
}

// keep saves the history, if there is somewhere to, and says whether the
// turn may still count as done.
func (r *repl) keep(msgs []llm.Message) bool {
	if r.sess == nil {
		return true
	}
	if err := r.sess.save(msgs); err != nil {
		fmt.Fprintf(r.errOut, "session not saved: %v\n", err)
		return !r.mustSave
	}
	return true
}

// announce writes the pid file naming the session, if there is a pid.
func (r *repl) announce() {
	if r.sess == nil || r.pid == 0 {
		return
	}
	if err := r.sess.announce(r.pid); err != nil {
		fmt.Fprintf(r.errOut, "session not announced: %v\n", err)
	}
}

// send runs one turn and tells how it ended, and whether it went to the end.
func (r *repl) send(text string) bool {
	ctx, cancel := r.turnCtx()
	defer cancel()
	stream, trace := r.out, r.errOut
	if r.final {
		stream, trace = io.Discard, io.Discard
		if r.verbose {
			stream, trace = r.errOut, r.errOut
		}
	}
	hooks := agentkit.Hooks{
		OnText: func(chunk string) { fmt.Fprint(stream, chunk) },
		OnToolCall: func(c agentkit.ToolCall) {
			fmt.Fprintf(trace, "\n[%s %s]\n", c.Name, c.Arguments)
		},
		OnToolResult: func(res agentkit.ToolResult) {
			if res.Err != "" {
				fmt.Fprintf(trace, "[%s failed: %s]\n", res.Name, res.Err)
				return
			}
			fmt.Fprintf(trace, "[%s: %d bytes]\n", res.Name, len(res.Content))
		},
	}
	// Each model call starts with the history so far: what the turn added
	// (the message, the tool calls and their results) is saved then, for a
	// terminal to show it while the turn goes on.
	hooks.Prepare = func(msgs []llm.Message) []llm.Message {
		if r.sess != nil {
			r.sess.save(msgs) // a failure is told at the end of the turn
		}
		if t := tokensMsg(msgs); t != "" {
			r.tokens = t
		}
		r.report("working", "", "")
		return msgs
	}
	// A message asking for tools is saved before they run: the call shows
	// while it runs, before what is queued meanwhile.
	hooks.OnStepEnd = func() {
		if r.sess != nil {
			r.sess.save(r.conv.Messages())
		}
	}
	onCall := hooks.OnToolCall
	hooks.OnToolCall = func(c agentkit.ToolCall) {
		r.report("working", "", c.Name)
		onCall(c)
	}
	// The spinner shows on a terminal in both modes; -compact also counts
	// the tool calls on one line, and a log gets the compact count printed
	// once done.
	var ct *compactTrace
	if trace != io.Discard && (r.compact || r.tty) {
		ct = &compactTrace{w: trace, tty: r.tty, lines: !r.compact}
		hooks.OnText = func(chunk string) {
			ct.text()
			fmt.Fprint(stream, chunk)
		}
		hooks.OnReasoning = func(string) { ct.reasoning() }
		hooks.OnToolCall = func(c agentkit.ToolCall) {
			r.report("working", "", c.Name)
			if ct.lines {
				ct.line(fmt.Sprintf("\n[%s %s]\n", c.Name, c.Arguments))
				return
			}
			ct.call()
		}
		hooks.OnToolResult = func(res agentkit.ToolResult) {
			switch {
			case !ct.lines:
				ct.result(res.Err != "")
			case res.Err != "":
				ct.line(fmt.Sprintf("[%s failed: %s]\n", res.Name, res.Err))
			default:
				ct.line(fmt.Sprintf("[%s: %d bytes]\n", res.Name, len(res.Content)))
			}
		}
		prepare := hooks.Prepare
		hooks.Prepare = func(msgs []llm.Message) []llm.Message {
			msgs = prepare(msgs)
			ct.wait()
			return msgs
		}
		ct.start()
	}
	hooks.OnQueued = r.onQueued
	turn, err := r.conv.Send(ctx, text, hooks)
	r.unsent = turn.Unsent
	if ct != nil {
		ct.done()
	}
	fmt.Fprintln(stream)
	if r.final && err == nil && !turn.Interrupted {
		msgs := r.conv.Messages()
		answer := strings.TrimSpace(msgs[len(msgs)-1].Content)
		// A model that stops without a word, its tokens spent on thinking
		// for instance, has not done the task: that is no success.
		if answer == "" || answer == "…" {
			err = errors.New("the model ended its turn without an answer")
		} else {
			fmt.Fprintln(r.out, answer)
		}
	}
	r.usage = r.usage.Add(turn.Usage)
	if r.verbose {
		u := r.usage
		fmt.Fprintf(r.errOut, "(%d steps, input %d, output %d)\n", turn.Steps, u.InputTokens, u.OutputTokens)
	}
	saved := r.keep(r.conv.Messages())
	switch {
	case turn.Interrupted:
		r.report("idle", "", "")
		fmt.Fprintln(r.errOut, "(interrupted)")
		return false
	case err != nil:
		r.report("error", "", err.Error())
		fmt.Fprintf(r.errOut, "error: %v\n", err)
		return false
	}
	r.report("done", "", "")
	return saved
}
