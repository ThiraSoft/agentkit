package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

// gated answers each model call with "answer N" once let through, and
// records what it was sent.
type gated struct {
	mu       sync.Mutex
	requests [][]llm.Message
	called   chan struct{}
	gate     chan struct{}
}

func (g *gated) Stream(ctx context.Context, msgs []llm.Message, _ []llm.Tool, onChunk func(string) error) (*llm.Message, error) {
	g.mu.Lock()
	g.requests = append(g.requests, msgs)
	n := len(g.requests)
	g.mu.Unlock()
	g.called <- struct{}{}
	select {
	case <-g.gate:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	text := "answer " + string(rune('0'+n))
	onChunk(text)
	return &llm.Message{Role: "assistant", Content: text}, nil
}

func (g *gated) Chat(context.Context, []llm.Message, []llm.Tool) (*llm.Message, error) {
	return nil, errors.New("not used")
}
func (g *gated) Name() string      { return "gated" }
func (g *gated) ModelName() string { return "gated" }

func (g *gated) last() []llm.Message {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.requests[len(g.requests)-1]
}

func ttyREPL(t *testing.T) (*gated, *repl, *io.PipeWriter, chan error, *syncBuffer, *screen) {
	t.Helper()
	g := &gated{called: make(chan struct{}, 8), gate: make(chan struct{})}
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: g})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { agent.Close() })
	out := &syncBuffer{}
	s := newScreen(out, 24, 80)
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: s, errOut: s}
	in, typed := io.Pipe()
	done := make(chan error, 1)
	go func() { done <- r.runTTY(in, s) }()
	return g, r, typed, done, out, s
}

func wait(t *testing.T, c chan struct{}) {
	t.Helper()
	select {
	case <-c:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out")
	}
}

// What is typed while the agent works goes to its next step.
func TestTTYQueuesWhileWorking(t *testing.T) {
	g, r, typed, done, out, _ := ttyREPL(t)
	typed.Write([]byte("hi\r"))
	wait(t, g.called)
	typed.Write([]byte("and this\r"))
	waitUntil(t, func() bool { return strings.Contains(out.String(), "1 queued") })
	g.gate <- struct{}{} // answer 1, then the queued message goes on
	wait(t, g.called)
	if m := g.last(); m[len(m)-1].Content != "and this" {
		t.Errorf("second request ends with %+v", m[len(m)-1])
	}
	g.gate <- struct{}{}
	waitUntil(t, func() bool { return len(r.conv.Messages()) == 5 })
	typed.Write([]byte("/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
	if n := len(r.conv.Messages()); n != 5 {
		t.Errorf("history has %d messages, want 5", n)
	}
}

// Alt-Enter cuts the turn and sends at once.
func TestTTYSendNow(t *testing.T) {
	g, r, typed, done, _, _ := ttyREPL(t)
	typed.Write([]byte("slow\r"))
	wait(t, g.called)
	typed.Write([]byte("queued\r"))
	typed.Write([]byte("urgent\x1b\r"))
	wait(t, g.called)
	if m := g.last(); m[len(m)-1].Content != "queued\n\nurgent" {
		t.Errorf("request ends with %q", m[len(m)-1].Content)
	}
	g.gate <- struct{}{}
	waitUntil(t, func() bool { return len(r.conv.Messages()) == 5 })
	typed.Write([]byte("/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
}

// Ctrl-C cuts the turn and gives back what was queued, to edit.
func TestTTYCancelGivesBackTheQueue(t *testing.T) {
	g, r, typed, done, out, s := ttyREPL(t)
	typed.Write([]byte("slow\r"))
	wait(t, g.called)
	typed.Write([]byte("later\r\x03"))
	// The line reads "later" while it is typed too: the turn must be cut.
	waitUntil(t, func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return string(s.line) == "later" && strings.Contains(out.String(), "(interrupted)")
	})
	// Ctrl-C at rest with a line clears it, then leaves.
	typed.Write([]byte("\x03\x03"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
	if n := len(r.conv.Messages()); n != 3 {
		t.Errorf("history has %d messages, want 3 (system, slow, …)", n)
	}
}

func waitUntil(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

// A line that starts with a slash and is no command is a message, run as
// a turn like any other.
func TestTTYSlashLineIsAMessage(t *testing.T) {
	g, r, typed, done, _, _ := ttyREPL(t)
	typed.Write([]byte("/etc/hosts\r"))
	wait(t, g.called)
	typed.Write([]byte("\x03"))
	waitUntil(t, func() bool { return len(r.conv.Messages()) == 3 })
	// The loop may not have seen the turn end yet: /quit leaves either way.
	typed.Write([]byte("/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
	if got := r.conv.Messages()[1].Content; got != "/etc/hosts" {
		t.Errorf("sent %q", got)
	}
}

// Two Alt-Enter before the turn is cut both go.
func TestTTYSendNowTwice(t *testing.T) {
	g, r, typed, done, _, _ := ttyREPL(t)
	typed.Write([]byte("slow\r"))
	wait(t, g.called)
	typed.Write([]byte("one\x1b\rtwo\x1b\r"))
	wait(t, g.called)
	if m := g.last(); m[len(m)-1].Content != "one\n\ntwo" {
		t.Errorf("request ends with %q", m[len(m)-1].Content)
	}
	g.gate <- struct{}{}
	waitUntil(t, func() bool { return len(r.conv.Messages()) == 5 })
	typed.Write([]byte("/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
}

// finished waits for the REPL to return, for two seconds at most.
func finished(t *testing.T, done chan error) error {
	t.Helper()
	select {
	case err := <-done:
		return err
	case <-time.After(2 * time.Second):
		t.Fatal("the REPL did not return")
		return nil
	}
}

// A bracketed paste is one message, its newlines kept.
func TestTTYPasteIsOneMessage(t *testing.T) {
	g, r, typed, done, _, _ := ttyREPL(t)
	typed.Write([]byte("\x1b[200~line one\nline two\x1b[201~\r"))
	wait(t, g.called)
	if m := g.last(); m[len(m)-1].Content != "line one\nline two" {
		t.Errorf("sent %q", m[len(m)-1].Content)
	}
	g.gate <- struct{}{}
	waitUntil(t, func() bool { return len(r.conv.Messages()) == 3 })
	typed.Write([]byte("/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
}

// An escape alone is dropped after a moment, and does not eat the key
// that follows.
func TestTTYLoneEscape(t *testing.T) {
	g, _, typed, done, _, s := ttyREPL(t)
	typed.Write([]byte("\x1b"))
	time.Sleep(150 * time.Millisecond)
	typed.Write([]byte("hi"))
	waitUntil(t, func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return string(s.line) == "hi"
	})
	_ = g
	typed.Write([]byte("\x15/quit\r"))
	if err := finished(t, done); err != nil {
		t.Fatal(err)
	}
}

// Once closed, the screen draws nothing more, and a status report does
// not count as text on the row.
func TestScreenClosedAndStatus(t *testing.T) {
	var out bytes.Buffer
	s := newScreen(&out, 24, 80)
	s.Write([]byte("\x1b]7501;id=x\x1b\\"))
	if !s.lineStart {
		t.Error("a status report moved the row on")
	}
	s.close()
	out.Reset()
	s.Write([]byte("\x1b]7501;state=clear\x1b\\"))
	s.setNote("x")
	if got := out.String(); got != "\x1b]7501;state=clear\x1b\\" {
		t.Errorf("after close: %q", got)
	}
}
