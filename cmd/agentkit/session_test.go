package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

func noCut() (context.Context, context.CancelFunc) { return context.WithCancel(context.Background()) }

// history renders msgs as role:content|...
func history(msgs []llm.Message) string {
	var got []string
	for _, m := range msgs {
		got = append(got, m.Role+":"+m.Content)
	}
	return strings.Join(got, "|")
}

// readLines parses every line of a session file.
func readLines(t *testing.T, path string) []map[string]any {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]any
	for _, l := range strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n") {
		var m map[string]any
		if err := json.Unmarshal([]byte(l), &m); err != nil {
			t.Fatalf("line %q: %v", l, err)
		}
		out = append(out, m)
	}
	return out
}

// A -session file is taken up by the next run, which keeps the system
// prompt the first began with; it grows by lines, never rewritten.
func TestSessionTakenUp(t *testing.T) {
	path := filepath.Join(t.TempDir(), "task.jsonl")
	home := t.TempDir()
	run := func(system, text, reply string) *agentkit.Conversation {
		t.Helper()
		agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &canned{replies: []string{reply}}})
		if err != nil {
			t.Fatal(err)
		}
		defer agent.Close()
		sess, hist, err := openSession(home, "/w", path, false, "")
		if err != nil {
			t.Fatal(err)
		}
		conv := agent.NewConversation(system)
		if len(hist) > 0 {
			conv = agent.NewConversation(hist[0].Content, hist[1:]...)
		}
		var out, errOut bytes.Buffer
		r := &repl{agent: agent, conv: conv, out: &out, errOut: &errOut, turnCtx: noCut, sess: sess, mustSave: true}
		if !r.send(text) {
			t.Fatalf("turn failed: %s", errOut.String())
		}
		return conv
	}
	run("first system", "do it", "done")
	first := readLines(t, path)
	conv := run("second system", "and fix that", "fixed")
	want := "system:first system|user:do it|assistant:done|user:and fix that|assistant:fixed"
	if got := history(conv.Messages()); got != want {
		t.Fatalf("history %s", got)
	}
	lines := readLines(t, path)
	if len(first) != 3 || len(lines) != 5 {
		t.Fatalf("%d lines after the first run, %d after the second, want 3 and 5", len(first), len(lines))
	}
	if lines[0]["sessionId"] != lines[4]["sessionId"] {
		t.Error("the second run wrote another session id")
	}
}

// The lines have the shape of Claude Code's transcripts for what a reader
// of those shows; the reasoning is not in it.
func TestSessionClaudeShape(t *testing.T) {
	tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) { return "seen", nil }}
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &calling{}, Tools: []agentkit.Tool{tool}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	sess, _, err := openSession(t.TempDir(), "/w", "", false, "")
	if err != nil {
		t.Fatal(err)
	}
	var out, errOut bytes.Buffer
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, turnCtx: noCut, sess: sess}
	if !r.send("go") {
		t.Fatal(errOut.String())
	}
	var shape []string
	for _, l := range readLines(t, sess.path) {
		s := l["type"].(string)
		if m, ok := l["message"].(map[string]any); ok {
			switch c := m["content"].(type) {
			case string:
				s += ":" + c
			case []any:
				for _, b := range c {
					b := b.(map[string]any)
					s += ":" + b["type"].(string)
					if b["name"] != nil {
						s += "=" + b["name"].(string)
					}
				}
			}
		}
		if l["uuid"] == "" || l["agentkit"] == nil {
			t.Errorf("line %v lacks its uuid or its message", l)
		}
		shape = append(shape, s)
	}
	want := "system|user:go|assistant:text:tool_use=look|user:tool_result|assistant:text"
	if got := strings.Join(shape, "|"); got != want {
		t.Fatalf("lines %s, want %s", got, want)
	}

	m := llm.Message{Role: "assistant", Content: "x", Reasoning: "secret", ThinkingBlocks: []json.RawMessage{json.RawMessage(`{"type":"thinking","thinking":"secret"}`)}}
	raw, _ := json.Marshal(sess.line(m, "now").Message)
	if strings.Contains(string(raw), "secret") {
		t.Fatalf("the reasoning shows: %s", raw)
	}
}

// What a turn adds is in the file before the turn ends: a terminal shows
// it while the tools run, the call under way included.
func TestSessionLive(t *testing.T) {
	sess, _, err := openSession(t.TempDir(), "/w", "", false, "")
	if err != nil {
		t.Fatal(err)
	}
	var during []map[string]any
	tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) {
		during = readLines(t, sess.path)
		return "seen", nil
	}}
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &calling{}, Tools: []agentkit.Tool{tool}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var out, errOut bytes.Buffer
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, turnCtx: noCut, sess: sess}
	r.send("go")
	if len(during) != 3 || during[1]["type"] != "user" || during[2]["type"] != "assistant" {
		t.Fatalf("while the tool ran the file held %v, want the system prompt, the message and the call", during)
	}
}

// A history rewritten (a cut turn, a /reset) is written as a truncate line
// and what follows, and read back as it is.
func TestSessionTruncate(t *testing.T) {
	home, path := t.TempDir(), filepath.Join(t.TempDir(), "s.jsonl")
	sess, _, err := openSession(home, "/w", path, false, "")
	if err != nil {
		t.Fatal(err)
	}
	msgs := []llm.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "a"}, {Role: "assistant", Content: "half"}}
	if err := sess.save(msgs); err != nil {
		t.Fatal(err)
	}
	msgs[2].Content = "…"
	msgs = append(msgs, llm.Message{Role: "user", Content: "b"})
	if err := sess.save(msgs); err != nil {
		t.Fatal(err)
	}
	if err := sess.save(msgs[:1]); err != nil { // a /reset
		t.Fatal(err)
	}
	if err := sess.save(append(msgs[:1:1], llm.Message{Role: "user", Content: "c"})); err != nil {
		t.Fatal(err)
	}
	lines := readLines(t, path)
	if len(lines) != 8 || lines[3]["type"] != "truncate" || lines[3]["length"] != 2.0 || lines[6]["length"] != 1.0 {
		t.Fatalf("lines %v", lines)
	}
	_, hist, err := openSession(home, "/w", path, false, "")
	if err != nil {
		t.Fatal(err)
	}
	if got := history(hist); got != "system:s|user:c" {
		t.Fatalf("history %s", got)
	}
}

// A line cut short by a run that died is not read, and the next save starts
// a line of its own.
func TestSessionCutLine(t *testing.T) {
	home, path := t.TempDir(), filepath.Join(t.TempDir(), "s.jsonl")
	sess, _, _ := openSession(home, "/w", path, false, "")
	sess.save([]llm.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "a"}})
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	f.WriteString(`{"type":"assistant","agentkit":{"role":"assis`)
	f.Close()

	sess, hist, err := openSession(home, "/w", path, false, "")
	if err != nil {
		t.Fatal(err)
	}
	if got := history(hist); got != "system:s|user:a" {
		t.Fatalf("history %s", got)
	}
	if err := sess.save(append(hist, llm.Message{Role: "assistant", Content: "b"})); err != nil {
		t.Fatal(err)
	}
	if _, hist, err = openSession(home, "/w", path, false, ""); err != nil || history(hist) != "system:s|user:a|assistant:b" {
		t.Fatalf("history %s, err %v", history(hist), err)
	}
}

// A session in the former format (one JSON array) is refused, not taken
// for an empty one and appended to.
func TestSessionFormerFormat(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s.json")
	os.WriteFile(path, []byte(`[{"role":"system","content":"s"}]`), 0o600)
	if _, _, err := openSession(t.TempDir(), "/w", path, false, ""); err == nil || !strings.Contains(err.Error(), "former format") {
		t.Fatalf("err %v", err)
	}
	os.WriteFile(path, []byte(`{"type":"user","agentkit":{"role":"user","content":"x"}}`+"\n"), 0o600)
	if _, _, err := openSession(t.TempDir(), "/w", path, false, ""); err == nil {
		t.Fatal("a session with no system prompt was read")
	}
}

// Without -session the file is under the agentkit directory, named by the
// working directory and the session id; -continue takes the last one of the
// directory, -resume the one of an id, and a /reset starts a new one.
func TestSessionAuto(t *testing.T) {
	home := t.TempDir()
	sess, hist, err := openSession(home, "/home/me/my.repo", "", false, "")
	if err != nil || hist != nil {
		t.Fatalf("hist %v, err %v", hist, err)
	}
	if want := filepath.Join(home, "projects", "-home-me-my-repo", sess.id+".jsonl"); sess.path != want {
		t.Fatalf("path %s, want %s", sess.path, want)
	}
	if _, err := os.Stat(sess.path); err == nil {
		t.Fatal("the file was written before anything was said")
	}
	sess.save([]llm.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "one"}})
	first := sess.id

	sess.reset()
	if sess.id == first {
		t.Fatal("/reset kept the session")
	}
	sess.save([]llm.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "two"}})

	c, hist, err := openSession(home, "/home/me/my.repo", "", true, "")
	if err != nil || c.id != sess.id || history(hist) != "system:s|user:two" {
		t.Fatalf("-continue: id %v, history %s, err %v", c, history(hist), err)
	}
	r, hist, err := openSession(home, "/elsewhere", "", false, first)
	if err != nil || r.id != first || history(hist) != "system:s|user:one" {
		t.Fatalf("-resume: history %s, err %v", history(hist), err)
	}
	if _, _, err := openSession(home, "/nothing/here", "", true, ""); err == nil {
		t.Fatal("-continue with no session found one")
	}

	// The pid file names the session and its transcript.
	if err := c.announce(4242); err != nil {
		t.Fatal(err)
	}
	var pf map[string]any
	raw, _ := os.ReadFile(c.pidFile(4242))
	json.Unmarshal(raw, &pf)
	if pf["sessionId"] != c.id || pf["transcript"] != c.path {
		t.Fatalf("pid file %v", pf)
	}
}

// On a terminal, agentkit reports its state (OSC 7501): idle at the prompt,
// working with the tool it runs and the size of the conversation, done at
// the end of a turn, error on a failure.
func TestStatusReports(t *testing.T) {
	tool := agentkit.Tool{Name: "look", Run: func(context.Context, json.RawMessage) (string, error) { return "seen", nil }}
	agent, err := agentkit.New(context.Background(), agentkit.Config{ProviderImpl: &calling{}, Tools: []agentkit.Tool{tool}})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var out, errOut, status bytes.Buffer
	r := &repl{agent: agent, conv: agent.NewConversation("s"), out: &out, errOut: &errOut, turnCtx: noCut, status: &status}
	r.run(strings.NewReader("go\n/quit\n"))
	r.clearStatus()
	var got []string
	for _, rec := range strings.Split(status.String(), "\x1b\\") {
		if rec == "" {
			continue
		}
		rec = strings.TrimPrefix(rec, "\x1b]7501;")
		var state, msg string
		for _, kv := range strings.Split(rec, ":") {
			k, v, _ := strings.Cut(kv, "=")
			switch k {
			case "state":
				state = v
			case "msg":
				raw, _ := base64.StdEncoding.DecodeString(v)
				msg = string(raw)
			case "id", "app":
				if v != "agentkit" {
					t.Errorf("%s=%s", k, v)
				}
			}
		}
		got = append(got, strings.TrimSuffix(state+" "+msg, " "))
	}
	want := "idle|working|working look|working|done|clear"
	if strings.Join(got, "|") != want {
		t.Fatalf("reports %q, want %s", strings.Join(got, "|"), want)
	}
	if tokensMsg([]llm.Message{{Usage: &llm.Usage{InputTokens: 22800, OutputTokens: 300}}}) != "23k tokens" {
		t.Error("tokens")
	}
}

// The queue is written as Claude Code writes its own: enqueue, then dequeue
// and attachment when the message reaches the model, the user message that
// carries it meta; remove when it does not. The history read back is the
// same.
func TestSessionQueue(t *testing.T) {
	path := filepath.Join(t.TempDir(), "q.jsonl")
	sess, _, err := openSession(t.TempDir(), "/w", path, false, "")
	if err != nil {
		t.Fatal(err)
	}
	msgs := []llm.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "go"}}
	if err := sess.save(msgs); err != nil {
		t.Fatal(err)
	}
	sess.queueOp("enqueue", "a")
	sess.queueOp("enqueue", "b")
	sess.deliver([]string{"a", "b"}, "a\n\nb")
	msgs = append(msgs, llm.Message{Role: "assistant", Content: "…"}, llm.Message{Role: "user", Content: "a\n\nb"})
	if err := sess.save(msgs); err != nil {
		t.Fatal(err)
	}
	sess.queueOp("enqueue", "c")
	sess.queueOp("remove", "c")
	msgs = append(msgs, llm.Message{Role: "assistant", Content: "ok"}, llm.Message{Role: "user", Content: "a\n\nb"})
	if err := sess.save(msgs); err != nil {
		t.Fatal(err)
	}

	var got []string
	for _, l := range readLines(t, path) {
		s := l["type"].(string)
		if op, ok := l["operation"].(string); ok {
			s += ":" + op
			if c, ok := l["content"].(string); ok {
				s += ":" + c
			}
		}
		if a, ok := l["attachment"].(map[string]any); ok {
			s += ":" + a["type"].(string) + ":" + a["prompt"].(string) + ":" + a["origin"].(map[string]any)["kind"].(string)
		}
		if l["isMeta"] == true {
			s += ":meta"
		}
		got = append(got, s)
	}
	want := "system|user|queue-operation:enqueue:a|queue-operation:enqueue:b|" +
		"queue-operation:dequeue|attachment:queued_command:a:human|queue-operation:dequeue|attachment:queued_command:b:human|" +
		"assistant|user:meta|queue-operation:enqueue:c|queue-operation:remove:c|assistant|user"
	if g := strings.Join(got, "|"); g != want {
		t.Errorf("lines\n got %s\nwant %s", g, want)
	}

	again, hist, err := openSession(t.TempDir(), "/w", path, false, "")
	if err != nil {
		t.Fatal(err)
	}
	_ = again
	if history(hist) != history(msgs) {
		t.Errorf("history read back %q, want %q", history(hist), history(msgs))
	}
}
