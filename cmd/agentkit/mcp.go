package main

// agentkit mcp serves an agent as an MCP server with one tool: it takes a
// task, runs it in a new conversation and gives the answer. A client such
// as Claude Code launches it over stdio, or reaches it by URL with -http.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/ThiraSoft/agentkit"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// runMCP is agentkit mcp -config file [-name n] [-description d] [-http addr].
func runMCP(args []string, errOut io.Writer) error {
	fs := flag.NewFlagSet("mcp", flag.ContinueOnError)
	fs.SetOutput(errOut)
	config := fs.String("config", "", "the agent's file, or its name, as for agentkit -config")
	provider := fs.String("provider", "", "without -config: the provider")
	model := fs.String("model", "", "without -config: the model")
	baseURL := fs.String("base-url", "", "without -config: the provider's base URL")
	system := fs.String("system", "", "the system prompt, else the config's, else a helpful assistant's")
	name := fs.String("name", "", "the tool's name, the config file's name by default")
	description := fs.String("description", "", "what the tool does, as the client's model reads it")
	workdir := fs.String("workdir", "", "the directory the built-in tools work in, instead of the config's")
	addr := fs.String("http", "", "serve streamable HTTP on this address instead of stdio: :8090 is 127.0.0.1:8090, 0.0.0.0:8090 every interface, with no authentication")
	fs.Usage = func() {
		fmt.Fprint(errOut, `usage: agentkit mcp -config file [flags]

Serves the agent over MCP, as one tool that takes a task and gives the
agent's answer; each call is a new conversation. Over stdio by default,
for a client that launches it:

  claude mcp add implementer -- agentkit mcp -config implementer.md

`)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("mcp takes no argument, got %q", fs.Arg(0))
	}
	cfg, err := loadConfig(*config, *provider, *model, *baseURL)
	if err != nil {
		return err
	}
	if *workdir != "" {
		cfg.Workdir = *workdir
	}
	toolName := *name
	if toolName == "" {
		toolName = "agent"
		if *config != "" {
			toolName = strings.TrimSuffix(filepath.Base(*config), filepath.Ext(*config))
		}
	}
	desc := *description
	if desc == "" {
		desc = "An agent. Give it a task with all the context it needs: it sees nothing else, and answers when done."
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	agent, err := agentkit.New(ctx, cfg)
	if err != nil {
		return err
	}
	defer agent.Close()
	tool := agent.AsTool(toolName, desc, systemPrompt(*system, agent.System()), agentkit.Hooks{})
	server, err := agentkit.NewMCPServer("agentkit-"+toolName, version, tool)
	if err != nil {
		return err
	}
	if *addr == "" {
		// The client closing stdin is the end of the session, not an error.
		err := server.Run(ctx, &sdk.StdioTransport{})
		if ctx.Err() != nil || errors.Is(err, io.EOF) {
			return nil
		}
		return err
	}
	// No host is this machine alone: whoever reaches the server runs the
	// agent, its tools included.
	listen := *addr
	if strings.HasPrefix(listen, ":") {
		listen = "127.0.0.1" + listen
	}
	ln, err := net.Listen("tcp", listen)
	if err != nil {
		return err
	}
	fmt.Fprintf(errOut, "agentkit: serving %s on http://%s\n", toolName, ln.Addr())
	srv := &http.Server{Handler: agentkit.MCPHandler(server)}
	go func() {
		<-ctx.Done()
		srv.Close()
	}()
	if err := srv.Serve(ln); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}
