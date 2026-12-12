package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

// canned answers each model call with the next of its replies.
type canned struct {
	replies []string
	calls   int
}

func (c *canned) Stream(_ context.Context, _ []llm.Message, _ []llm.Tool, onChunk func(string) error) (*llm.Message, error) {
	r := c.replies[c.calls]
	c.calls++
	if err := onChunk(r); err != nil {
		return nil, err
	}
	return &llm.Message{Role: "assistant", Content: r, Usage: &llm.Usage{InputTokens: 10, OutputTokens: 2}}, nil
}

func (c *canned) Chat(context.Context, []llm.Message, []llm.Tool) (*llm.Message, error) {
	return nil, errors.New("canned: Chat is not used")
}
func (c *canned) Name() string      { return "canned" }
func (c *canned) ModelName() string { return "canned" }

func TestREPL(t *testing.T) {
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &canned{replies: []string{"hello there", "again"}}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var out, errOut bytes.Buffer
	r := &repl{
		agent:   agent,
		conv:    agent.NewConversation("s"),
		out:     &out,
		errOut:  &errOut,
		turnCtx: func() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) },
	}
	if err := r.run(strings.NewReader("hi\n/usage\n\n/reset\nyo\n/tools\n/quit\nnever sent\n")); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "hello there") || !strings.Contains(out.String(), "again") {
		t.Fatalf("out %q", out.String())
	}
	for _, want := range []string{"input 10, output 2, cache read 0, cache write 0", "(history cleared)", "(no tools)"} {
		if !strings.Contains(errOut.String(), want) {
			t.Errorf("errOut %q lacks %q", errOut.String(), want)
		}
	}
	// system, "yo", "again": /reset cleared the first exchange, /quit
	// stopped before the last line.
	if n := len(r.conv.Messages()); n != 3 {
		t.Fatalf("history has %d messages, want 3", n)
	}
}

func TestLoadConfigFlags(t *testing.T) {
	if _, err := loadConfig("", "", "", ""); err == nil {
		t.Error("no -config and no -provider accepted")
	}
	if _, err := loadConfig("agent.json", "openai", "", ""); err == nil {
		t.Error("-config with -provider accepted")
	}
	cfg, err := loadConfig("", "openai-compat", "m", "http://localhost:8080/v1")
	if err != nil || cfg.Provider != "openai-compat" || cfg.Model != "m" || cfg.BaseURL != "http://localhost:8080/v1" {
		t.Fatalf("cfg %+v, err %v", cfg, err)
	}
}

func TestSystemPrompt(t *testing.T) {
	if systemPrompt("flag", "config") != "flag" || systemPrompt("", "config") != "config" || systemPrompt("", "") != "You are a helpful assistant." {
		t.Fatal("wrong precedence")
	}
}

// With -p, stdout gets the answer alone, and what came before goes nowhere,
// or to stderr with -v.
func TestFinalAnswerAlone(t *testing.T) {
	tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) { return "seen", nil }}
	provider := &calling{}
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: provider, Tools: []agentkit.Tool{tool}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var out, errOut bytes.Buffer
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, final: true,
		turnCtx: func() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) }}
	if !r.send("go") {
		t.Fatalf("turn failed: %s", errOut.String())
	}
	if out.String() != "Report: done.\n" {
		t.Fatalf("out %q", out.String())
	}
	if errOut.Len() != 0 {
		t.Fatalf("errOut %q", errOut.String())
	}
	out.Reset()
	r.verbose = true
	provider.calls = 0
	r.send("again")
	if out.String() != "Report: done.\n" || !strings.Contains(errOut.String(), "Let me look.") || !strings.Contains(errOut.String(), "[look") {
		t.Fatalf("out %q, errOut %q", out.String(), errOut.String())
	}
}

// calling asks for the look tool once, then answers.
type calling struct{ calls int }

func (c *calling) Stream(_ context.Context, _ []llm.Message, _ []llm.Tool, onChunk func(string) error) (*llm.Message, error) {
	c.calls++
	if c.calls == 1 {
		onChunk("Let me look.")
		return &llm.Message{Role: "assistant", Content: "Let me look.", ToolCalls: []llm.ToolCall{{ID: "1", Type: "function", Function: llm.FunctionCall{Name: "look", Arguments: json.RawMessage(`{}`)}}}}, nil
	}
	onChunk("Report: done.")
	return &llm.Message{Role: "assistant", Content: "Report: done."}, nil
}

func (c *calling) Chat(context.Context, []llm.Message, []llm.Tool) (*llm.Message, error) {
	return nil, errors.New("not used")
}
func (c *calling) Name() string      { return "calling" }
func (c *calling) ModelName() string { return "calling" }

// An answer with nothing in it is a failed turn under -p.
func TestFinalAnswerEmpty(t *testing.T) {
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &canned{replies: []string{""}}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var out, errOut bytes.Buffer
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, final: true,
		turnCtx: func() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) }}
	if r.send("go") || out.Len() != 0 || !strings.Contains(errOut.String(), "without an answer") {
		t.Fatalf("out %q, errOut %q", out.String(), errOut.String())
	}
}

// -compact counts the tool calls on one line: printed once done in a log,
// rewritten in place on a terminal, with the failures counted apart.
func TestCompactTrace(t *testing.T) {
	for _, tc := range []struct {
		name     string
		tty      bool
		fail     bool
		want     []string
		unwanted []string
	}{
		{"log", false, false, []string{"Let me look.", "\n[1 tool call]\n", "Report: done."}, []string{"[look", "⠋", "\r"}},
		{"terminal", true, false, []string{"⠋ 0s\r\033[KLet me look.", "\n\r\033[K[1 tool call]\r\033[K⠋ [1 tool call] · 0s\r\033[K[1 tool call]\nReport: done."}, []string{"[look"}},
		{"failed", false, true, []string{"[1 tool call, 1 failed]"}, []string{"failed:"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) {
				if tc.fail {
					return "", errors.New("no light")
				}
				return "seen", nil
			}}
			agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &calling{}, Tools: []agentkit.Tool{tool}})
			if err != nil {
				t.Fatal(err)
			}
			defer agent.Close()
			var out, errOut bytes.Buffer
			r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut,
				final: true, verbose: true, compact: true, tty: tc.tty,
				turnCtx: func() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) }}
			if !r.send("go") {
				t.Fatalf("turn failed: %s", errOut.String())
			}
			if out.String() != "Report: done.\n" {
				t.Fatalf("out %q", out.String())
			}
			for _, w := range tc.want {
				if !strings.Contains(errOut.String(), w) {
					t.Errorf("errOut %q lacks %q", errOut.String(), w)
				}
			}
			for _, u := range tc.unwanted {
				if strings.Contains(errOut.String(), u) {
					t.Errorf("errOut %q has %q", errOut.String(), u)
				}
			}
		})
	}
}

// While agentkit waits, the spinner turns and counts the seconds; it goes
// as soon as the model answers.
func TestCompactSpinner(t *testing.T) {
	var buf syncBuffer
	clock := time.Unix(0, 0)
	var mu sync.Mutex
	c := &compactTrace{w: &buf, tty: true, now: func() time.Time { mu.Lock(); defer mu.Unlock(); return clock }}
	c.start()
	c.wait()
	c.reasoning() // the model thinks: the spinner says so
	mu.Lock()
	clock = clock.Add(3 * time.Second)
	mu.Unlock()
	time.Sleep(3 * spinTick)
	c.text()
	got := buf.String()
	c.done()
	if !strings.Contains(got, "⠋ 0s") || !strings.Contains(got, "Thinking... 3s") || !strings.HasSuffix(got, "\r\033[K") {
		t.Fatalf("trace %q", got)
	}
	if after := buf.String(); after != got {
		t.Fatalf("the spinner drew after the answer: %q", after[len(got):])
	}
}

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// Without -compact, a terminal gets the spinner too, and a line per tool
// call and result as before; a log gets no spinner.
func TestSpinnerWithoutCompact(t *testing.T) {
	for _, tty := range []bool{true, false} {
		tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) { return "seen", nil }}
		agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &calling{}, Tools: []agentkit.Tool{tool}})
		if err != nil {
			t.Fatal(err)
		}
		var out, errOut bytes.Buffer
		r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, tty: tty,
			turnCtx: func() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) }}
		if !r.send("go") {
			t.Fatalf("turn failed: %s", errOut.String())
		}
		agent.Close()
		trace := errOut.String()
		if strings.Contains(trace, "Thinking") {
			t.Errorf("tty %v: Thinking shown for a model that does not reason: %q", tty, trace)
		}
		if !strings.Contains(trace, "[look {}]") || !strings.Contains(trace, "[look: 4 bytes]") {
			t.Errorf("tty %v: trace %q lacks the tool lines", tty, trace)
		}
		if spin := strings.Contains(trace, "⠋ 0s"); spin != tty {
			t.Errorf("tty %v: spinner %v in %q", tty, spin, trace)
		}
		if !strings.Contains(out.String(), "Let me look.") || !strings.Contains(out.String(), "Report: done.") {
			t.Errorf("tty %v: out %q", tty, out.String())
		}
	}
}
