<p align="center">
  <img src="docs/logo/banner.svg" alt="agentkit: build LLM agents in Go" width="760">
</p>

[![Go Reference](https://pkg.go.dev/badge/github.com/ThiraSoft/agentkit.svg)](https://pkg.go.dev/github.com/ThiraSoft/agentkit)
[![test](https://github.com/ThiraSoft/agentkit/actions/workflows/test.yml/badge.svg)](https://github.com/ThiraSoft/agentkit/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An agent loop in Go, as a library: a model, Go tools and MCP servers. The
`Agent` holds the provider and the tools; each `Conversation` holds its own
history, and a `Send` runs the model and its tools until the final answer.

## What it does, and what it leaves to you

agentkit does:

- the loop: model call, tool calls (in parallel), results back to the
  model, until an answer without tool calls or `MaxSteps`;
- streaming, interruption (a new `Send` cuts the running one), messages
  queued for the turn under way (`Queue`), and hooks on every step;
- providers for the main APIs and any OpenAI-compatible server, with
  retries on transient errors;
- MCP servers over stdio, SSE or streamable HTTP, whose tools sit next to
  your Go tools, and the other way round: an agent served over MCP;
- images and sounds: in a message (`SendMessage`), and in what a tool returns
  (`Tool.RunMedia`, or an MCP tool). Anthropic takes images only;
- sub-agents: an agent that another calls as a tool.

agentkit does not do long-term memory, persistence of conversations or
prompt templates. It holds no global state and writes no file, unless you
turn on its built-in file tools: keep `Conversation.Messages()` wherever
you like and pass it back to `NewConversation`.

## Install

```sh
go get github.com/ThiraSoft/agentkit
```

Requires Go 1.26 or later.

## Example

```go
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/ThiraSoft/agentkit"
	"github.com/ThiraSoft/agentkit/llm"
)

func main() {
	ctx := context.Background()

	agent, err := agentkit.New(ctx, agentkit.Config{
		Provider: "gemini",
		Model:    "gemini-2.5-flash-lite", // key: GEMINI_API_KEY
		Tools: []agentkit.Tool{{
			Name:        "clock",
			Description: "Tells the time.",
			Parameters:  llm.ToolParams{Type: "object", Properties: llm.ToolProperties{}},
			Run: func(ctx context.Context, args json.RawMessage) (string, error) {
				return time.Now().Format("15:04"), nil
			},
		}},
	})
	if err != nil {
		log.Fatal(err)
	}
	defer agent.Close()

	conv := agent.NewConversation("Answer in one sentence.")
	turn, err := conv.Send(ctx, "What time is it?", agentkit.Hooks{
		OnText: func(chunk string) { fmt.Print(chunk) },
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\n(%d step(s))\n", turn.Steps)
}
```

## Providers

Set `Config.Provider` and `Config.Model`. `APIKey` and `BaseURL` in the
config take precedence over the environment variable and the default URL.

| Provider | Key from | Default URL |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com/v1` |
| `gemini` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` |
| `anthropic` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com/v1` |
| `mistral` | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` |
| `ollama` | none | `http://localhost:11434` |
| `llamacpp` | none | `LLAMACPP_URL` (without `/v1`), or `http://localhost:8080`; if using `BaseURL`, include `/v1` (e.g. `http://localhost:8080/v1`) |
| `openai-compat` | `Config.APIKey` | none: `BaseURL` is required, e.g. `http://localhost:8000/v1` ; asks for usage with stream_options, which a strict server may refuse (then use llm.NewOpenAICompat) |

Your own provider: implement `llm.Provider` and pass it as
`Config.ProviderImpl`. For a server that speaks the OpenAI chat/completions
format but needs its own settings (headers, extra body fields, timeout),
start from `llm.NewOpenAICompat` and wrap it with `llm.WithRetry`.

`Config.Temperature` and `Config.MaxTokens` go to every provider built by name,
in its own terms (`max_completion_tokens` for OpenAI, `maxOutputTokens` for
Gemini, `num_predict` for Ollama). Left unset, the provider's default holds;
Anthropic, which requires a cap, gets 32000. A provider given as ProviderImpl,
or built with llm.NewOpenAICompat, takes these options itself (ExtraBody for
the latter).

`Config.PromptCache` marks the prompt for caching on Anthropic, which has to
be told: the tools and the system prompt, and the conversation as it grows.
OpenAI and Gemini cache on their own. Either way, `Turn.Usage` says how many
prompt tokens came from the cache.

## Hooks

`Hooks` are all optional and run in the goroutine of `Send`:

- `OnText(chunk)`: streamed text;
- `OnToolCall(call)` and `OnToolResult(result)`: each tool call and its
  result, the results as the tools finish (the history keeps them in the
  order of the calls);
- `Approve(call) bool`: return false to refuse a call; the model is told;
- `OnStepEnd()`: the model finished a message that asks for tools;
- `OnFinish()`: the answer is complete; it may block (for instance while a
  voice finishes speaking);
- `Prepare(msgs) msgs`: rewrite what is sent to the model at each step,
  without touching the history;
- `OnInterrupt(written) kept`: choose what stays in the history when a turn
  is cut;
- `OnQueued(text)`: a message given to `Queue` goes to the model.

## Queued messages

`Send` during a turn cuts it. `Queue` does not: the message waits for the
turn's next step and reaches the model after the results of the tools
under way. In the history it goes at the end of the last result,
introduced as the user's, since a user message right after tool results
breaks what several providers require. Queued while the model writes its
answer, it makes the turn go on once the answer is complete. Messages
queued together go as one.

```go
go conv.Send(ctx, "Refactor the parser.", hooks)
// later, from another goroutine, while it works:
if !conv.Queue("Keep the old function names.") {
	// no turn running, or the one running is ending: send it
	conv.Send(ctx, "Keep the old function names.", hooks)
}
```

A turn that ends before it could send what it took (an error, `MaxSteps`,
an interruption) gives it back in `Turn.Unsent`.

## Sub-agents

`agent.AsTool(name, description, system, hooks)` makes an agent a tool of
another: it takes a `task`, runs it in a new conversation and gives the
answer. `Config.SubAgents` builds them along with the agent, and closes them
with it:

```go
agent, err := agentkit.New(ctx, agentkit.Config{
	Provider: "anthropic",
	Model:    "claude-sonnet-5",
	SubAgents: []agentkit.SubAgent{{
		Name:        "implementer",
		Description: "Does one bounded coding task in the repository and reports what it changed.",
		Config:      implementerCfg, // a local model, with the built-in tools
	}},
})
```

A config file names them under `agents`, each in its own file (see below).
A sub-agent without a `Workdir` works in its parent's.
A sub-agent that reaches `MaxSteps` gives what it wrote with a note that it
stopped, rather than an error.

## Context

agentkit sends the whole history at every step. `KeepTurns(n)` and
`KeepTokens(budget)` are ready-made `Prepare` hooks that send only the last
turns, or as many as fit in a token budget (a rough four bytes per token),
always with the system prompt and the turn under way. They cut at a user
message, so a tool call never loses its result, and the history itself
stays whole. With PromptCache, a sliding window changes the cached prefix at
every turn: only the tools and the system prompt are read back from the cache.

## Tools

A `Tool` describes its arguments with `Parameters`, or with `Schema`, a raw
JSON Schema that can say more (enums, nested objects, bounds). `NewTool`
writes the schema from a Go type and decodes the arguments into it:

```go
type forecastArgs struct {
	City string `json:"city" jsonschema:"the city to forecast"`
	Days int    `json:"days,omitempty" jsonschema:"how many days, 1 by default"`
}

forecast, err := agentkit.NewTool("forecast", "Weather forecast for a city.",
	func(ctx context.Context, args forecastArgs) (string, error) {
		return lookup(ctx, args.City, args.Days)
	})
```

A panic in a tool is recovered: the model is told the tool failed.

## Usage

`Turn.Usage` sums the tokens of the model calls of a `Send`: `InputTokens`
(the whole prompt, cache included), `OutputTokens`, `CacheReadTokens` and
`CacheWriteTokens`, as far as the provider reports them. Each message a
provider returns carries its own in `llm.Message.Usage`.

## Structured output

`Config.ResponseSchema` makes the model answer with JSON that follows a
schema, which `SchemaFor` writes from a Go type:

```go
type verdict struct {
	Spam   bool   `json:"spam"`
	Reason string `json:"reason"`
}

schema, err := agentkit.SchemaFor[verdict]()
agent, err := agentkit.New(ctx, agentkit.Config{Provider: "openai", Model: "gpt-5-mini", ResponseSchema: schema})
conv := agent.NewConversation("Classify the message.")
_, err = conv.Send(ctx, text, agentkit.Hooks{})
msgs := conv.Messages()
var v verdict
err = json.Unmarshal([]byte(msgs[len(msgs)-1].Content), &v)
```

Not every model takes a response schema together with tools. With tools, Turn.Text joins the text of every step; the answer is the last message.

## Configuration file

`LoadConfig` reads a `Config` from JSON, everything but the Go tools:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-5",
  "apiKey": "${ANTHROPIC_API_KEY}",
  "maxTokens": 8192,
  "promptCache": true,
  "mcp": [{"name": "files", "transport": "stdio", "command": "files-mcp --root /tmp"}]
}
```

The other fields are `baseURL`, `maxSteps`, `maxToolResult`, `temperature`,
`responseSchema`, `extraBody`, `timeout`, `dropReasoning`, `thinking`, `tools`,
`workdir`, `system` and `agents`. `${VAR}` in
`apiKey`, `baseURL`, `workdir` and the MCP servers is replaced by the
environment variable; an unknown field is an error.

`agents` lists sub-agents, each read from its own file, relative to the one
that names it; a file may not name itself, directly or through another:

```json
"agents": [{"name": "implementer", "description": "Does one bounded coding task.", "config": "implementer.md"}]
```

A file whose name ends in `.md` holds the same fields in a YAML front matter,
and the system prompt in the Markdown body that follows, as written:

```markdown
---
provider: anthropic
model: claude-sonnet-5
apiKey: ${ANTHROPIC_API_KEY}
tools: [read_file, grep]
---

You are a careful engineer.

- Read before you change anything.
```

`extraBody` adds raw fields to the body of every request, for the providers
that speak OpenAI's format: `top_p`, `presence_penalty`,
`chat_template_kwargs` and whatever else the server reads. `timeout`, in
seconds, is the longest one model call may take: 600 by default for the
OpenAI format, too short for a local model that thinks at length.

What a model thinks, streamed apart as `reasoning_content`, is kept in
`Message.Reasoning` and goes back with the history, as llama.cpp reads it:
Qwen's template renders it for the turn under way, so a model working
through tools keeps its train of thought from one step to the next.
`dropReasoning` sends the history back without it. Which past turns keep
theirs is the template's business: Qwen's takes `preserve_thinking` in
`chat_template_kwargs`.

`thinking`, true or false, turns the model's reasoning on or off; absent, the
model keeps its default. Each provider gets the knob its model takes:
`chat_template_kwargs.enable_thinking` for `llamacpp` and `openai-compat`, as
llama.cpp reads it; `think` for Ollama; `thinkingConfig` for Gemini 2.5 and
after; `thinking` or `output_config.effort` for Claude 3.7 and after;
`reasoning_effort` for OpenAI's reasoning models. A model that has no such
knob, Mistral's among them, is left as it is, and so is one that cannot do
what is asked: Gemini 2.5 Pro and Gemini 3 always think, and Claude Opus 5
and after think, at the lowest effort, when told not to. What Ollama, Gemini
and Claude think is kept in `Message.Reasoning` too, and Claude's thinking
blocks go back with the turn under way, as its tools need. `system` is kept
in `Config.System` for the caller; `cmd/agentkit` uses it.

## Built-in tools

agentkit comes with tools for an agent that works on code: `read_file`,
`write_file`, `edit_file`, `list_dir`, `grep` and `bash`. An agent has none
of them unless its config names them, in `Config.Builtins` or `tools` in the
file:

```json
{
  "provider": "openai-compat",
  "baseURL": "http://127.0.0.1:8080/v1",
  "tools": ["read_file", "edit_file", "grep", "bash"],
  "workdir": "~/src/project"
}
```

They work in `Workdir`, the current directory when empty. The file tools
cannot leave it, through `..` or a link; `bash` runs `sh -c` there and can
do whatever the process can, so name it only for an agent you would let type
in your terminal. `BuiltinTools(dir, names)` builds them for a Config of your
own. [`examples/implementer.json`](examples/implementer.json) is an agent
that implements a bounded task in a repository, with all of them.

`bash` can also start a command in the background (`"background": true`),
a server or a long build: it answers at once with a job id, and brings
`job_output`, `job_kill` and `job_list` along to follow its jobs. A job's
end, with the last of its output, comes to `Agent.Notifications()`, a
`Notice` whose `Text` is for the model to `Queue` or `Send`. `Agent.Close` kills the jobs
still running.

## MCP

```go
agent, err := agentkit.New(ctx, agentkit.Config{
	Provider: "openai-compat",
	BaseURL:  "http://localhost:8080/v1",
	Model:    "local",
	MCP: []mcp.ServerConfig{
		{Name: "files", Transport: "stdio", Command: "/usr/local/bin/files-mcp --root /tmp"},
		{Name: "search", Transport: "streamable", URL: "https://mcp.example.com/mcp",
			Headers: map[string]string{"Authorization": "Bearer ${SEARCH_TOKEN}"}},
	},
})
```

`New` fails if a server does not answer, or if two tools share a name. The
`mcp` package can also be used alone: `mcp.Dial` for one server,
`mcp.NewManager` for a list.

The other way round, `NewMCPServer(name, version, tools...)` serves tools
over MCP: Go tools, built-in ones, or an agent through `AsTool`. Run it on
stdio for a client that launches it, or behind its `Handler` for one that
reaches it by URL:

```go
server, err := agentkit.NewMCPServer("implementer", "1.0",
	agent.AsTool("implementer", "Does one bounded coding task.", "", agentkit.Hooks{}))
err = server.ServeStdio(ctx)
// or: http.ListenAndServe("127.0.0.1:8090", server.Handler())
```

## Command line

`cmd/agentkit` is a small terminal client, handy to try a model or an MCP
server:

```sh
go install github.com/ThiraSoft/agentkit/cmd/agentkit@latest
agentkit -config agent.json
agentkit -provider gemini -model gemini-2.5-flash
```

`-config` takes a file, or an agent's name: `-config bob` looks for `bob`,
`bob.md` or `bob.json` in the working directory, then in
`~/.config/agentkit` (`$XDG_CONFIG_HOME/agentkit`). `agentkit init bob`
writes `~/.config/agentkit/bob.md`, a template with every field, for you to
fill in.

The answer streams on stdout, the tool calls on stderr. `/reset`, `/usage`,
`/tools` and `/quit` do what they say; Ctrl-C cuts the answer under way.
Each release on GitHub carries the binaries.

On a terminal, the line being typed stays on the last row while the answer
scrolls above it, so you can write while the agent works: Enter queues the
message for its next step, Alt-Enter cuts the turn and sends the message
now, Ctrl-C cuts the turn and gives back what was queued, to edit. A
background job that ends is queued the same way, or starts a turn of its
own when none runs. `-line` keeps the plain reading, one line at a time.

`agentkit mcp` serves an agent over MCP, as one tool that takes a task;
each call is a new conversation. Over stdio by default, or streamable HTTP
with `-http :8090` (127.0.0.1 alone unless a host is given; there is no authentication):

```sh
claude mcp add implementer -- agentkit mcp -config implementer.md
```

`-p` sends one message and leaves: stdout gets the last message alone, so a
script or another agent reads the answer and nothing else, and stderr the
errors; `-v` shows there what the model wrote on the way and its tool calls. The exit code is 1 when
the turn failed. `-workdir` overrides the config's.

The conversation is kept as it goes, one JSON line per message appended, in
`~/.agentkit/projects/<working directory>/<session id>.jsonl` (`$AGENTKIT_HOME`
moves `~/.agentkit`). `-continue` takes up the last conversation of the working
directory, `-resume <id>` the one of that id, and `-session file` keeps it in
that file instead, taken up if it exists:

```sh
agentkit -config examples/implementer.json -workdir . -session task.jsonl -p "Add a --json flag to cmd/list."
agentkit -config examples/implementer.json -workdir . -session task.jsonl -p "The test fails on Windows paths, fix that."
```

The lines follow the shape of Claude Code's transcripts (`type`, `uuid`,
`message.content` as text and `tool_use` blocks), with the whole message under
`agentkit`, plus the queue of messages typed during a turn as Claude Code
writes its own (`queue-operation` lines, a `queued_command` attachment when one
reaches the model), and while it runs each process names its session in
`~/.agentkit/sessions/<pid>.json`: a terminal that shows Claude Code's
conversations, such as neonmux, shows agentkit's the same way. On a terminal,
agentkit also reports its state through the Program Status Protocol (OSC 7501):
idle, working with the tool it runs and the size of the conversation, done or
error.

## Stability

agentkit is v0: the API may change before v1. Changes are listed in the
release notes.

## Tests

```sh
go test -race ./...
```

Integration tests talk to real models and are behind a build tag:

```sh
GEMINI_API_KEY=... go test -tags integration . -run TestGemini
AGENTKIT_OPENAI_URL=http://localhost:8080/v1 AGENTKIT_OPENAI_MODEL=local \
  go test -tags integration . -run TestOpenAICompat
```

## License

MIT, see [LICENSE](LICENSE).
