package agentkit

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/ThiraSoft/agentkit/llm"
)

func TestQueueWithoutATurn(t *testing.T) {
	conv := newTestAgent(t, &fakeProvider{}, Config{}).NewConversation("system")
	if conv.Queue("hello") {
		t.Error("Queue took a message with no turn running")
	}
}

// A message queued while a tool runs reaches the model at the next step,
// after the tool's result.
func TestQueueDuringATool(t *testing.T) {
	f := &fakeProvider{replies: []fakeReply{
		{calls: []llm.ToolCall{call("1", "slow", `{}`)}},
		{chunks: []string{"ok"}},
	}}
	var conv *Conversation
	slow := echoTool("slow", func(context.Context, json.RawMessage) (string, error) {
		if !conv.Queue("also this") {
			t.Error("Queue refused during a tool")
		}
		return "result", nil
	})
	conv = newTestAgent(t, f, Config{Tools: []Tool{slow}}).NewConversation("system")
	var queued string
	turn, err := conv.Send(context.Background(), "go", Hooks{OnQueued: func(s string) { queued = s }})
	if err != nil {
		t.Fatal(err)
	}
	// After tool results, the message goes with the last one.
	req := f.request(1)
	if roles(req) != "system,user,assistant,tool" || req[3].Content != "result"+queuedNote+"also this" {
		t.Errorf("second request %s %+v", roles(req), req)
	}
	if queued != "also this" || turn.Text != "ok" || len(turn.Unsent) != 0 {
		t.Errorf("queued %q, turn %+v", queued, turn)
	}
}

// Messages queued while the model answers make the turn go on, together.
func TestQueueDuringTheAnswer(t *testing.T) {
	block := make(chan struct{})
	f := &fakeProvider{replies: []fakeReply{
		{chunks: []string{"first"}, block: block},
		{chunks: []string{"second"}},
	}}
	conv := newTestAgent(t, f, Config{}).NewConversation("system")
	done := make(chan Turn)
	go func() {
		turn, err := conv.Send(context.Background(), "go", Hooks{})
		if err != nil {
			t.Error(err)
		}
		done <- turn
	}()
	waitFor(t, func() bool { return conv.Queue("a") })
	conv.Queue("b")
	close(block)
	turn := <-done
	req := f.request(1)
	if roles(req) != "system,user,assistant,user" || req[3].Content != "a\n\nb" {
		t.Errorf("second request %s %+v", roles(req), req)
	}
	if turn.Text != "first\n\nsecond" || turn.Steps != 2 {
		t.Errorf("turn %+v", turn)
	}
	if conv.Queue("late") {
		t.Error("Queue took a message after the turn")
	}
}

// A turn cut before its next step gives back what it did not send.
func TestQueueUnsentOnInterruption(t *testing.T) {
	block := make(chan struct{})
	defer close(block)
	f := &fakeProvider{replies: []fakeReply{{chunks: []string{"x"}, block: block}, {chunks: []string{"y"}}}}
	conv := newTestAgent(t, f, Config{}).NewConversation("system")
	done := make(chan Turn)
	go func() {
		turn, _ := conv.Send(context.Background(), "go", Hooks{})
		done <- turn
	}()
	waitFor(t, func() bool { return conv.Queue("later") })
	go conv.Send(context.Background(), "now", Hooks{})
	turn := <-done
	if !turn.Interrupted || len(turn.Unsent) != 1 || turn.Unsent[0] != "later" {
		t.Errorf("turn %+v", turn)
	}
}

// waitFor polls cond until it holds, for a second at most.
func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

// A turn that went on with a queued message and is then cut keeps the
// answer it gave before the message.
func TestQueueThenCutKeepsTheFirstAnswer(t *testing.T) {
	first, second := make(chan struct{}), make(chan struct{})
	defer close(second)
	f := &fakeProvider{replies: []fakeReply{
		{chunks: []string{"first"}, block: first},
		{chunks: []string{"half"}, block: second},
		{chunks: []string{"z"}},
	}}
	conv := newTestAgent(t, f, Config{}).NewConversation("system")
	done := make(chan Turn)
	go func() {
		turn, _ := conv.Send(context.Background(), "go", Hooks{})
		done <- turn
	}()
	waitFor(t, func() bool { return conv.Queue("a") })
	close(first)
	waitFor(t, func() bool { f.mu.Lock(); defer f.mu.Unlock(); return len(f.requests) == 2 })
	go conv.Send(context.Background(), "now", Hooks{})
	turn := <-done
	msgs := conv.Messages()
	if roles(msgs[:5]) != "system,user,assistant,user,assistant" || msgs[2].Content != "first" || msgs[4].Content != "half" {
		t.Errorf("history %s %+v", roles(msgs), msgs)
	}
	if !turn.Interrupted || turn.Text != "first\n\nhalf" {
		t.Errorf("turn %+v", turn)
	}
}

// An answer without a word before a queued message is stood for.
func TestQueueAfterAnEmptyAnswer(t *testing.T) {
	block := make(chan struct{})
	f := &fakeProvider{replies: []fakeReply{{block: block}, {chunks: []string{"ok"}}}}
	conv := newTestAgent(t, f, Config{}).NewConversation("system")
	done := make(chan struct{})
	go func() {
		conv.Send(context.Background(), "go", Hooks{})
		close(done)
	}()
	waitFor(t, func() bool { return conv.Queue("a") })
	close(block)
	<-done
	if got := roles(f.request(1)); got != "system,user,assistant,user" {
		t.Errorf("second request %s", got)
	}
	if got := assistantText(conv.Messages()); got != "ok" {
		t.Errorf("text %q", got)
	}
}
