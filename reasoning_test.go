package agentkit

import (
	"context"
	"testing"

	"github.com/ThiraSoft/agentkit/llm"
)

// thinker reports some reasoning, then answers.
type thinker struct{}

func (thinker) Stream(ctx context.Context, _ []llm.Message, _ []llm.Tool, onChunk func(string) error) (*llm.Message, error) {
	llm.ReportReasoning(ctx, "let me think")
	onChunk("done")
	return &llm.Message{Role: "assistant", Content: "done", Reasoning: "let me think"}, nil
}
func (thinker) Chat(context.Context, []llm.Message, []llm.Tool) (*llm.Message, error) {
	return nil, nil
}
func (thinker) Name() string      { return "thinker" }
func (thinker) ModelName() string { return "thinker" }

// Hooks.OnReasoning gets what the model thinks; the turn's text does not.
func TestOnReasoning(t *testing.T) {
	a, err := New(context.Background(), Config{ProviderImpl: thinker{}})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	var thought string
	turn, err := a.NewConversation("s").Send(context.Background(), "hi", Hooks{OnReasoning: func(s string) { thought += s }})
	if err != nil {
		t.Fatal(err)
	}
	if thought != "let me think" || turn.Text != "done" {
		t.Fatalf("thought %q, text %q", thought, turn.Text)
	}
	// Without the hook, nothing breaks.
	if _, err := a.NewConversation("s").Send(context.Background(), "hi", Hooks{}); err != nil {
		t.Fatal(err)
	}
}
