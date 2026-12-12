package agentkit

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ThiraSoft/agentkit/llm"
	"github.com/ThiraSoft/agentkit/mcp"
)

// An agent served over MCP is a tool of another agent, reached by URL.
func TestMCPServerServesAnAgent(t *testing.T) {
	sub := &fakeProvider{replies: []fakeReply{{chunks: []string{"done: 4"}}}}
	served := newTestAgent(t, sub, Config{System: "You add."})
	boom := echoTool("boom", func(context.Context, json.RawMessage) (string, error) { return "", errors.New("it broke") })
	panics := echoTool("panics", func(context.Context, json.RawMessage) (string, error) { panic("oops") })
	s, err := NewMCPServer("adder", "test", served.AsTool("adder", "does sums", "", Hooks{}), boom, panics)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(MCPHandler(s))
	t.Cleanup(srv.Close)

	main := &fakeProvider{replies: []fakeReply{
		{calls: []llm.ToolCall{call("1", "adder", `{"task":"2+2"}`), call("2", "boom", `{}`), call("3", "panics", `{}`)}},
		{chunks: []string{"4"}},
	}}
	a := newTestAgent(t, main, Config{MCP: []mcp.ServerConfig{{Name: "adder", Transport: "streamable", URL: srv.URL}}})
	if got := strings.Join(a.Tools(), ","); got != "adder,boom,panics" {
		t.Fatalf("tools %s", got)
	}
	if _, err := a.NewConversation("system").Send(context.Background(), "2+2?", Hooks{}); err != nil {
		t.Fatal(err)
	}
	req := main.request(1)
	if got := req[3].Content; got != "done: 4" {
		t.Errorf("adder gave %q", got)
	}
	if got := req[4].Content; !strings.Contains(got, "it broke") {
		t.Errorf("boom gave %q", got)
	}
	if got := req[5].Content; !strings.Contains(got, "panic: oops") {
		t.Errorf("panics gave %q", got)
	}
	if got := sub.request(0)[0].Content; got != "You add." {
		t.Errorf("served agent's system %q", got)
	}
}

func TestNewMCPServerRefusesDuplicates(t *testing.T) {
	tool := echoTool("x", func(context.Context, json.RawMessage) (string, error) { return "", nil })
	if _, err := NewMCPServer("s", "v", tool, tool); err == nil {
		t.Error("a tool declared twice was accepted")
	}
}
