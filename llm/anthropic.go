// anthropic.go: the Anthropic provider.

package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type anthropicProvider struct {
	apiKey      string
	baseURL     string
	Model       string
	version     string
	client      *http.Client
	maxTokens   int
	temperature *float64
	cache       bool
	schema      json.RawMessage
	thinking    map[string]any // the thinking field, nil when not asked
	effort      string         // output_config.effort, "" when not asked
}

func newAnthropicProvider(cfg Config) *anthropicProvider {
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 32000
	}
	var thinking map[string]any
	var effort string
	if cfg.Thinking != nil {
		thinking, effort = claudeThinking(cfg.Model, *cfg.Thinking, maxTokens)
	}
	return &anthropicProvider{
		apiKey:      or(cfg.APIKey, os.Getenv("ANTHROPIC_API_KEY")),
		baseURL:     or(cfg.BaseURL, "https://api.anthropic.com/v1"),
		Model:       cfg.Model,
		version:     "2023-06-01",
		client:      &http.Client{Timeout: timeout(cfg, 300*time.Second)},
		maxTokens:   maxTokens,
		temperature: cfg.Temperature,
		cache:       cfg.PromptCache,
		schema:      cfg.ResponseSchema,
		thinking:    thinking,
		effort:      effort,
	}
}

// request is the body of a Messages API request, without "stream".
func (p *anthropicProvider) request(messages []Message, tools []Tool) map[string]any {
	system, msgs := p.normalizeMessages(messages)
	body := map[string]any{
		"model":      p.Model,
		"max_tokens": p.maxTokens,
		"messages":   msgs,
	}
	switch {
	case system != "" && p.cache:
		// A breakpoint after the system prompt caches the tools too, which
		// come before it.
		body["system"] = []map[string]any{{
			"type":          "text",
			"text":          system,
			"cache_control": map[string]any{"type": "ephemeral"},
		}}
	case system != "":
		body["system"] = system
	}
	if p.cache {
		// Automatic caching: a breakpoint on the last block, which moves
		// along as the conversation grows.
		body["cache_control"] = map[string]any{"type": "ephemeral"}
	}
	if len(tools) > 0 {
		body["tools"] = p.convertTools(tools)
	}
	if p.temperature != nil && p.thinking["type"] != "enabled" {
		// A model thinking with a budget takes no temperature.
		body["temperature"] = *p.temperature
	}
	if p.thinking != nil {
		body["thinking"] = p.thinking
	}
	outputConfig := map[string]any{}
	if len(p.schema) > 0 {
		outputConfig["format"] = map[string]any{"type": "json_schema", "schema": p.schema}
	}
	if p.effort != "" {
		outputConfig["effort"] = p.effort
	}
	if len(outputConfig) > 0 {
		body["output_config"] = outputConfig
	}
	return body
}

func (p *anthropicProvider) ModelName() string { return p.Model }

func (p *anthropicProvider) Name() string { return "anthropic" }

// anthropicUsage is the usage object of the Messages API, where
// input_tokens leaves out what was read from or written to the cache.
type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
}

func (u anthropicUsage) usage() *Usage {
	return &Usage{
		InputTokens:      u.InputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens,
		OutputTokens:     u.OutputTokens,
		CacheReadTokens:  u.CacheReadInputTokens,
		CacheWriteTokens: u.CacheCreationInputTokens,
	}
}

// anthropicResponse is the body of a Messages API answer.
type anthropicResponse struct {
	Content    []json.RawMessage `json:"content"`
	StopReason string            `json:"stop_reason"`
	Usage      anthropicUsage    `json:"usage"`
}

func (p *anthropicProvider) Chat(ctx context.Context, messages []Message, tools []Tool) (*Message, error) {
	reqBody := p.request(messages, tools)

	body, _ := json.Marshal(reqBody)
	req, _ := http.NewRequestWithContext(ctx, "POST", p.baseURL+"/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", p.apiKey)
	req.Header.Set("anthropic-version", p.version)

	resp, err := p.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("anthropic error %d: %s", resp.StatusCode, body)
	}

	var result anthropicResponse

	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	msg := p.convertResponse(result)
	msg.Usage = result.Usage.usage()
	return msg, nil
}

func (p *anthropicProvider) Stream(ctx context.Context, messages []Message, tools []Tool, onChunk func(string) error) (*Message, error) {
	reqBody := p.request(messages, tools)
	reqBody["stream"] = true

	body, _ := json.Marshal(reqBody)
	req, _ := http.NewRequestWithContext(ctx, "POST", p.baseURL+"/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", p.apiKey)
	req.Header.Set("anthropic-version", p.version)

	resp, err := p.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("anthropic stream error %d: %s", resp.StatusCode, body)
	}

	reader := bufio.NewReader(resp.Body)
	fullMessage := &Message{Role: "assistant"}

	// State variables for event parsing
	var currentToolID string
	var currentToolName string
	var currentToolInputBuffer string
	// The thinking block being read, nil when the block is not one.
	var thinking map[string]any

	for {
		// Proactive check before reading
		select {
		case <-ctx.Done():
			// Context canceled, exit immediately
			return fullMessage, ctx.Err()
		default:
			// Continue
		}

		line, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			return fullMessage, err
		}

		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data: ") {
			continue
		}

		data := strings.TrimPrefix(line, "data: ")
		// Anthropic sometimes sends ping events or [DONE]

		var event struct {
			Type  string `json:"type"`
			Index int    `json:"index"`
			Delta struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				PartialJson string `json:"partial_json"`
				Thinking    string `json:"thinking"`
				Signature   string `json:"signature"`
			} `json:"delta"`
			ContentBlock struct {
				Type string `json:"type"`
				ID   string `json:"id"`
				Name string `json:"name"`
				Text string `json:"text"`
				Data string `json:"data"`
			} `json:"content_block"`
			Message struct {
				Usage anthropicUsage `json:"usage"`
			} `json:"message"`
			Usage *anthropicUsage `json:"usage"`
		}

		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}

		switch event.Type {
		case "content_block_start":
			switch event.ContentBlock.Type {
			case "thinking":
				thinking = map[string]any{"type": "thinking", "thinking": "", "signature": ""}
			case "redacted_thinking":
				thinking = map[string]any{"type": "redacted_thinking", "data": event.ContentBlock.Data}
			}
			if event.ContentBlock.Type == "tool_use" {
				currentToolID = event.ContentBlock.ID
				currentToolName = event.ContentBlock.Name
				currentToolInputBuffer = ""
			} else if event.ContentBlock.Type == "text" {
				// Start of a text block
				if event.ContentBlock.Text != "" {
					fullMessage.Content += event.ContentBlock.Text
					if onChunk != nil {
						if err := onChunk(event.ContentBlock.Text); err != nil {
							return fullMessage, err
						}
					}
				}
			}

		case "content_block_delta":
			if event.Delta.Type == "text_delta" {
				fullMessage.Content += event.Delta.Text
				if onChunk != nil {
					if err := onChunk(event.Delta.Text); err != nil {
						return fullMessage, err
					}
				}
			} else if event.Delta.Type == "input_json_delta" {
				currentToolInputBuffer += event.Delta.PartialJson
			} else if event.Delta.Type == "thinking_delta" && thinking != nil {
				thinking["thinking"] = thinking["thinking"].(string) + event.Delta.Thinking
				fullMessage.Reasoning += event.Delta.Thinking
				reasoning(ctx, event.Delta.Thinking)
			} else if event.Delta.Type == "signature_delta" && thinking != nil {
				thinking["signature"] = thinking["signature"].(string) + event.Delta.Signature
			}

		case "content_block_stop":
			if thinking != nil {
				raw, _ := json.Marshal(thinking)
				fullMessage.ThinkingBlocks = append(fullMessage.ThinkingBlocks, raw)
				thinking = nil
			}
			if currentToolID != "" {
				// End of a tool call
				fullMessage.ToolCalls = append(fullMessage.ToolCalls, ToolCall{
					ID:   currentToolID,
					Type: "function",
					Function: FunctionCall{
						Name:      currentToolName,
						Arguments: json.RawMessage(currentToolInputBuffer),
					},
				})
				currentToolID = ""
				currentToolName = ""
				currentToolInputBuffer = ""
			}

		case "message_start":
			fullMessage.Usage = event.Message.Usage.usage()

		case "message_delta":
			// output_tokens here is the count so far, not an increment.
			if event.Usage != nil {
				if fullMessage.Usage == nil {
					fullMessage.Usage = &Usage{}
				}
				fullMessage.Usage.OutputTokens = event.Usage.OutputTokens
			}

		case "message_stop":
			// End of message
		}
	}

	return fullMessage, nil
}

// normalizeMessages groups tool results into a single user message
func (p *anthropicProvider) normalizeMessages(messages []Message) (string, []map[string]any) {
	var system string
	var result []map[string]any

	// The turn under way starts after the last user message: the answers
	// in it, working through tools, go back with their thinking blocks.
	turn := 0
	for i, m := range messages {
		if m.Role == "user" {
			turn = i
		}
	}

	for i := 0; i < len(messages); i++ {
		msg := messages[i]

		// Extract system prompt
		if msg.Role == "system" {
			system += msg.Content + "\n"
			continue
		}

		// Normal user/assistant message
		if msg.Role != "tool" {
			content := p.buildContent(msg, i > turn)
			result = append(result, map[string]any{
				"role":    msg.Role,
				"content": content,
			})
			continue
		}

		// Tool results: group all subsequent ones
		toolResults := []any{}
		for i < len(messages) && messages[i].Role == "tool" {
			var content any = messages[i].Content
			if len(messages[i].Media) > 0 {
				blocks := anthropicMedia(messages[i].Media)
				if messages[i].Content != "" {
					blocks = append([]any{map[string]any{"type": "text", "text": messages[i].Content}}, blocks...)
				}
				content = blocks
			}
			toolResults = append(toolResults, map[string]any{
				"type":        "tool_result",
				"tool_use_id": messages[i].ToolID,
				"content":     content,
			})
			i++
		}
		i-- // Compensate for main loop i++

		result = append(result, map[string]any{
			"role":    "user",
			"content": toolResults,
		})
	}

	return system, result
}

// buildContent is the content of a user or assistant message; withThinking
// puts an answer's thinking blocks first, as it gave them.
func (p *anthropicProvider) buildContent(msg Message, withThinking bool) []any {
	content := []any{}

	if withThinking && msg.Role == "assistant" {
		for _, b := range msg.ThinkingBlocks {
			content = append(content, b)
		}
	}

	// Media, before the text that speaks of them. Only a user message can
	// carry them.
	if msg.Role == "user" {
		content = append(content, anthropicMedia(msg.Media)...)
	}

	// Text
	if msg.Content != "" {
		content = append(content, map[string]string{
			"type": "text",
			"text": msg.Content,
		})
	}

	// Tool uses
	for _, tc := range msg.ToolCalls {
		var input map[string]any
		json.Unmarshal(tc.Function.Arguments, &input)
		content = append(content, map[string]any{
			"type":  "tool_use",
			"id":    tc.ID,
			"name":  tc.Function.Name,
			"input": input,
		})
	}

	return content
}

// anthropicMedia is the content blocks of media. The Messages API takes
// images only: a note stands for anything else, so that the model can say it
// did not get it.
func anthropicMedia(media []Media) []any {
	var blocks []any
	for _, m := range media {
		if m.Type != MediaImage {
			blocks = append(blocks, map[string]any{
				"type": "text",
				"text": fmt.Sprintf("[%s attached, but this model cannot receive it]", m.Type),
			})
			continue
		}
		mime := m.MimeType
		if mime == "" {
			mime = "image/jpeg"
		}
		blocks = append(blocks, map[string]any{
			"type": "image",
			"source": map[string]any{
				"type":       "base64",
				"media_type": mime,
				"data":       base64.StdEncoding.EncodeToString(m.Data),
			},
		})
	}
	return blocks
}

func (p *anthropicProvider) convertTools(tools []Tool) []map[string]any {
	var result []map[string]any
	for _, t := range tools {
		result = append(result, map[string]any{
			"name":         t.Function.Name,
			"description":  t.Function.Description,
			"input_schema": t.Function.JSONSchema(),
		})
	}
	return result
}

// anthropicBlock is a content block of an answer, as much of it as is read.
type anthropicBlock struct {
	Type     string         `json:"type"`
	Text     string         `json:"text,omitempty"`
	ID       string         `json:"id,omitempty"`
	Name     string         `json:"name,omitempty"`
	Input    map[string]any `json:"input,omitempty"`
	Thinking string         `json:"thinking,omitempty"`
}

func (p *anthropicProvider) convertResponse(result anthropicResponse) *Message {
	msg := &Message{Role: "assistant"}

	for _, raw := range result.Content {
		var c anthropicBlock
		if err := json.Unmarshal(raw, &c); err != nil {
			continue
		}
		switch c.Type {
		case "thinking", "redacted_thinking":
			msg.Reasoning += c.Thinking
			msg.ThinkingBlocks = append(msg.ThinkingBlocks, raw)
		case "text":
			msg.Content += c.Text
		case "tool_use":
			args, _ := json.Marshal(c.Input)
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID:   c.ID,
				Type: "function",
				Function: FunctionCall{
					Name:      c.Name,
					Arguments: args,
				},
			})
		}
	}

	return msg
}
