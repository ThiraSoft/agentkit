package agentkit

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/ThiraSoft/agentkit/llm"
)

func TestSendMessageCarriesMedia(t *testing.T) {
	f := &fakeProvider{replies: []fakeReply{{chunks: []string{"a cat"}}}}
	c := newTestAgent(t, f, Config{}).NewConversation("sys")
	img := llm.Media{Type: llm.MediaImage, Data: []byte("x")}
	if _, err := c.SendMessage(context.Background(), llm.Message{Content: "what is it?", Media: []llm.Media{img}}, Hooks{}); err != nil {
		t.Fatal(err)
	}
	if m := f.request(0)[1]; m.Role != "user" || m.Content != "what is it?" || len(m.Media) != 1 {
		t.Errorf("sent %+v", m)
	}
}

func TestContinue(t *testing.T) {
	f := &fakeProvider{replies: []fakeReply{{chunks: []string{"hello"}}}}
	c := newTestAgent(t, f, Config{}).NewConversation("sys", llm.Message{Role: "user", Content: "hi"})
	turn, err := c.Continue(context.Background(), Hooks{})
	if err != nil || turn.Text != "hello" {
		t.Fatalf("turn %+v, %v", turn, err)
	}
	if got := roles(c.Messages()); got != "system,user,assistant" {
		t.Errorf("roles %v", got)
	}
}

// Cut before it wrote anything, a Continue leaves the answer before it.
func TestContinueCutKeepsTheLastAnswer(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	f := &fakeProvider{replies: []fakeReply{{block: make(chan struct{})}}}
	c := newTestAgent(t, f, Config{}).NewConversation("sys",
		llm.Message{Role: "user", Content: "hi"}, llm.Message{Role: "assistant", Content: "hello"})
	turn, err := c.Continue(ctx, Hooks{})
	if !errors.Is(err, context.Canceled) || !turn.Interrupted {
		t.Fatalf("turn %+v, %v", turn, err)
	}
	if got := c.Messages()[2].Content; got != "hello" {
		t.Errorf("the last answer became %q", got)
	}
}

func TestSequentialToolsAndOnMessage(t *testing.T) {
	var log []string
	tool := func(name string) Tool {
		return echoTool(name, func(context.Context, json.RawMessage) (string, error) {
			log = append(log, "run "+name)
			return name, nil
		})
	}
	f := &fakeProvider{replies: []fakeReply{
		{calls: []llm.ToolCall{call("1", "a", "{}"), call("2", "b", "{}")}},
		{chunks: []string{"end"}},
	}}
	c := newTestAgent(t, f, Config{SequentialTools: true, Tools: []Tool{tool("a"), tool("b")}}).NewConversation("sys")
	_, err := c.Send(context.Background(), "go", Hooks{
		OnToolCall:   func(tc ToolCall) { log = append(log, "call "+tc.Name) },
		OnToolResult: func(r ToolResult) { log = append(log, "result "+r.Name) },
		OnMessage:    func(m llm.Message) { log = append(log, "message "+m.Role+" "+m.Name) },
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"message assistant ",
		"call a", "run a", "result a", "message tool a",
		"call b", "run b", "result b", "message tool b",
		"message assistant "}
	if !slices.Equal(log, want) {
		t.Errorf("got  %q\nwant %q", log, want)
	}
}

func TestToolMediaReachesTheModel(t *testing.T) {
	img := llm.Media{Type: llm.MediaImage, MimeType: "image/png", Data: []byte("x")}
	f := &fakeProvider{replies: []fakeReply{{calls: []llm.ToolCall{call("1", "shot", "{}")}}, {chunks: []string{"seen"}}}}
	shot := Tool{Name: "shot", Parameters: llm.ToolParams{Type: "object"},
		RunMedia: func(context.Context, json.RawMessage) (string, []llm.Media, error) {
			return "ok", []llm.Media{img}, nil
		}}
	c := newTestAgent(t, f, Config{Tools: []Tool{shot}}).NewConversation("sys")
	if _, err := c.Send(context.Background(), "look", Hooks{}); err != nil {
		t.Fatal(err)
	}
	if m := f.request(1)[3]; m.Role != "tool" || m.Content != "ok" || len(m.Media) != 1 {
		t.Errorf("tool message %+v", m)
	}
}
