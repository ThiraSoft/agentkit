package agentkit

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// NewMCPServer serves tools over MCP, under the server name and version
// given: an agent through AsTool, Go tools, the built-in ones. A tool's
// error goes back to the client as a tool error, not a protocol one, and a
// panic is recovered as one. Run the server with its Run method on a
// transport (sdk.StdioTransport for a process launched by its client), or
// behind MCPHandler.
func NewMCPServer(name, version string, tools ...Tool) (*sdk.Server, error) {
	s := sdk.NewServer(&sdk.Implementation{Name: name, Version: version}, nil)
	seen := map[string]bool{}
	for _, t := range tools {
		if t.Name == "" || t.Run == nil {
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
	return s, nil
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
		out, runErr := t.Run(ctx, args)
		if runErr != nil {
			return mcpError(runErr.Error()), nil
		}
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: out}}}, nil
	}
}

func mcpError(msg string) *sdk.CallToolResult {
	return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: msg}}}
}

// MCPHandler serves s over streamable HTTP, the transport of MCP servers
// reached by a URL. It checks no one: whoever reaches it runs the tools,
// so listen on 127.0.0.1, or put authentication in front.
func MCPHandler(s *sdk.Server) http.Handler {
	return sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return s }, nil)
}
