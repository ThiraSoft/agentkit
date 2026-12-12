package llm

import "context"

// reasoningKey is the context key of the function that receives the
// model's reasoning as it streams.
type reasoningKey struct{}

// WithReasoning returns ctx carrying fn: a provider's Stream that gets it
// calls fn with each chunk of what the model thinks before it answers,
// for the providers that stream it apart (OpenAI-compatible servers,
// Anthropic, Ollama). Stream has no parameter for it, so that the Provider
// interface stays as it is. A nil fn changes nothing.
func WithReasoning(ctx context.Context, fn func(chunk string)) context.Context {
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, reasoningKey{}, fn)
}

// ReportReasoning calls the function ctx carries, if any, with chunk: what
// a Provider's Stream does with each chunk of reasoning, a Provider written
// outside this package included.
func ReportReasoning(ctx context.Context, chunk string) { reasoning(ctx, chunk) }

// reasoning calls the function ctx carries, if any, with chunk.
func reasoning(ctx context.Context, chunk string) {
	if chunk == "" {
		return
	}
	if fn, ok := ctx.Value(reasoningKey{}).(func(string)); ok {
		fn(chunk)
	}
}
