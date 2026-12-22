package agentkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/ThiraSoft/agentkit/llm"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// MCPServer serves tools over MCP. See NewMCPServer.
type MCPServer struct {
	s *sdk.Server
}

// NewMCPServer serves tools over MCP, under the server name and version
// given: an agent through AsTool, Go tools, the built-in ones. A tool's
// error goes back to the client as a tool error, not a protocol one, and a
// panic is recovered as one.
func NewMCPServer(name, version string, tools ...Tool) (*MCPServer, error) {
	s := sdk.NewServer(&sdk.Implementation{Name: name, Version: version}, nil)
	seen := map[string]bool{}
	for _, t := range tools {
		if t.Name == "" || !t.runnable() {
			return nil, fmt.Errorf("agentkit: tool %q has no name or no Run func", t.Name)
		}
		if seen[t.Name] {
			return nil, fmt.Errorf("agentkit: tool %q is declared twice", t.Name)
		}
		seen[t.Name] = true
		schema := t.Schema
		if len(schema) == 0 {
			raw, err := json.Marshal(t.Parameters)
			if err != nil {
				return nil, fmt.Errorf("agentkit: tool %q: %w", t.Name, err)
			}
			schema = raw
		}
		if err := objectSchema(schema); err != nil {
			return nil, fmt.Errorf("agentkit: tool %q: %w", t.Name, err)
		}
		s.AddTool(&sdk.Tool{Name: t.Name, Description: t.Description, InputSchema: schema}, mcpHandler(t))
	}
	return &MCPServer{s: s}, nil
}

// ServeStdio serves the tools on stdin and stdout, for a client that
// launches the process, until ctx is done or the client closes stdin.
func (m *MCPServer) ServeStdio(ctx context.Context) error {
	err := m.s.Run(ctx, &sdk.StdioTransport{})
	if ctx.Err() != nil || errors.Is(err, io.EOF) {
		return nil
	}
	return err
}

func mcpHandler(t Tool) sdk.ToolHandler {
	return func(ctx context.Context, req *sdk.CallToolRequest) (res *sdk.CallToolResult, err error) {
		defer func() {
			if p := recover(); p != nil {
				res, err = mcpError(fmt.Sprintf("panic: %v", p)), nil
			}
		}()
		var args json.RawMessage
		if req.Params != nil {
			args = req.Params.Arguments
		}
		out, media, runErr := t.run(ctx, args)
		if runErr != nil {
			return mcpError(runErr.Error()), nil
		}
		content := []sdk.Content{&sdk.TextContent{Text: out}}
		for _, m := range media {
			if m.Type == llm.MediaAudio {
				content = append(content, &sdk.AudioContent{Data: m.Data, MIMEType: m.MimeType})
			} else {
				content = append(content, &sdk.ImageContent{Data: m.Data, MIMEType: m.MimeType})
			}
		}
		return &sdk.CallToolResult{Content: content}, nil
	}
}

func mcpError(msg string) *sdk.CallToolResult {
	return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: msg}}}
}

// Handler serves the tools over streamable HTTP, the transport of MCP
// servers reached by a URL. It checks no one: whoever reaches it runs the
// tools, so listen on 127.0.0.1, or put authentication in front.
func (m *MCPServer) Handler() http.Handler {
	return sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return m.s }, nil)
}
