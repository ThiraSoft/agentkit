package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

var png = Media{Type: MediaImage, MimeType: "image/png", Data: []byte("png")}

// toolTurn is a question with an image, a tool call and its result, with an
// image too.
func toolTurn() []Message {
	return []Message{
		{Role: "user", Content: "look", Media: []Media{png}},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "c1", Type: "function", Function: FunctionCall{Name: "shot", Arguments: json.RawMessage(`{}`)}}}},
		{Role: "tool", ToolID: "c1", Name: "shot", Content: "done", Media: []Media{png}},
	}
}

func asJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestAnthropicMedia(t *testing.T) {
	_, msgs := (&anthropicProvider{}).normalizeMessages(toolTurn())
	image := `{"source":{"data":"cG5n","media_type":"image/png","type":"base64"},"type":"image"}`
	if got, want := asJSON(t, msgs[0]["content"]), `[`+image+`,{"text":"look","type":"text"}]`; got != want {
		t.Errorf("user content %s, want %s", got, want)
	}
	if got, want := asJSON(t, msgs[2]["content"]), `[{"content":[{"text":"done","type":"text"},`+image+`],"tool_use_id":"c1","type":"tool_result"}]`; got != want {
		t.Errorf("tool content %s, want %s", got, want)
	}
}

// Anthropic takes no sound: the model is told, rather than nothing said.
func TestAnthropicAudioIsNoted(t *testing.T) {
	_, msgs := (&anthropicProvider{}).normalizeMessages([]Message{{Role: "user", Media: []Media{{Type: MediaAudio, Data: []byte("wav")}}}})
	if got := asJSON(t, msgs[0]["content"]); !strings.Contains(got, "audio attached") {
		t.Errorf("content %s", got)
	}
}

func TestGeminiToolMedia(t *testing.T) {
	_, msgs := (&geminiProvider{}).convertMessages(toolTurn())
	parts := msgs[2]["parts"].([]map[string]any)
	if len(parts) != 2 || parts[0]["functionResponse"] == nil || parts[1]["inline_data"] == nil {
		t.Errorf("tool parts %v", parts)
	}
}

// In OpenAI's format the image of a tool result goes into a user message
// after the results, once all of them are given.
func TestOpenAIToolMedia(t *testing.T) {
	in := toolTurn()
	in[1].ToolCalls = append(in[1].ToolCalls, ToolCall{ID: "c2", Type: "function", Function: FunctionCall{Name: "shot"}})
	in = append(in, Message{Role: "tool", ToolID: "c2", Name: "shot", Content: "nothing"})
	out := toOpenAIMessages(in, "", false)
	var roles []string
	for _, m := range out {
		roles = append(roles, m.Role)
	}
	if got := strings.Join(roles, " "); got != "user assistant tool tool assistant user" {
		t.Fatalf("roles %s", got)
	}
	if out[2].Content != "done" {
		t.Errorf("tool content %v", out[2].Content)
	}
	if got := asJSON(t, out[5].Content); !strings.Contains(got, "data:image/png;base64,cG5n") {
		t.Errorf("content %s", got)
	}
	if len(in[2].Media) != 1 {
		t.Error("the history lost its media")
	}
}
