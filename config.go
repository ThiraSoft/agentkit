package agentkit

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"

	"github.com/ThiraSoft/agentkit/mcp"
)

// fileConfig is the JSON that LoadConfig reads.
type fileConfig struct {
	Provider       string             `json:"provider"`
	Model          string             `json:"model"`
	BaseURL        string             `json:"baseURL"`
	APIKey         string             `json:"apiKey"`
	MaxSteps       int                `json:"maxSteps"`
	MaxToolResult  int                `json:"maxToolResult"`
	Temperature    *float64           `json:"temperature"`
	MaxTokens      int                `json:"maxTokens"`
	PromptCache    bool               `json:"promptCache"`
	ResponseSchema json.RawMessage    `json:"responseSchema"`
	MCP            []mcp.ServerConfig `json:"mcp"`
	Tools          []string           `json:"tools"`
	Workdir        string             `json:"workdir"`
	System         string             `json:"system"`
	ExtraBody      map[string]any     `json:"extraBody"`
	Timeout        int                `json:"timeout"`
	DropReasoning  bool               `json:"dropReasoning"`
	Thinking       *bool              `json:"thinking"`
	Agents         []fileSubAgent     `json:"agents"`
}

// fileSubAgent is an entry of agents: a sub-agent whose config is another
// file, relative to the one that names it.
type fileSubAgent struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Config      string `json:"config"`
}

// placeholder matches the ${VAR} that LoadConfig expands.
var placeholder = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)\}`)

// LoadConfig reads a Config from a JSON file:
//
//	{
//	  "provider": "openai-compat",
//	  "model": "local",
//	  "baseURL": "http://localhost:8080/v1",
//	  "apiKey": "${LOCAL_KEY}",
//	  "maxSteps": 20,
//	  "maxToolResult": 32768,
//	  "temperature": 0.7,
//	  "maxTokens": 4096,
//	  "promptCache": false,
//	  "responseSchema": {"type": "object"},
//	  "extraBody": {"top_p": 0.8, "chat_template_kwargs": {"enable_thinking": true}},
//	  "timeout": 1800,
//	  "dropReasoning": false,
//	  "thinking": true,
//	  "mcp": [{"name": "files", "transport": "stdio", "command": "files-mcp --root /tmp"}],
//	  "tools": ["read_file", "edit_file", "grep"],
//	  "workdir": "~/src/project",
//	  "system": "You are a careful engineer.",
//	  "agents": [{"name": "implementer", "description": "Does one bounded coding task.", "config": "implementer.md"}]
//	}
//
// agents are sub-agents (Config.SubAgents), each read from its own file,
// relative to this one; a file may not name itself, directly or not.
// timeout is in seconds, the longest one model call may take. Only provider is required. tools names built-in tools (Config.Builtins),
// none if absent. ${VAR} in apiKey, baseURL and workdir is replaced by the
// environment variable, and a leading ~ in workdir by the home directory; in
// mcp, Dial does the same when it connects.
// Every field that is unknown, of the wrong type, missing (provider; model
// for a provider that needs it; baseURL for openai-compat) or out of range
// is told at once, by name, in a *ConfigError. Tools and ProviderImpl, being Go, are for
// the caller to add to the returned Config.
//
// A file whose name ends in .md is Markdown instead: the same fields in a
// YAML front matter between two "---" lines, and the system prompt in the
// body that follows, as it is written. system in the front matter and a
// body together are an error.
//
//	---
//	provider: anthropic
//	model: claude-sonnet-5
//	tools: [read_file, grep]
//	---
//
//	You are a careful engineer.
func LoadConfig(path string) (Config, error) {
	return loadConfig(path, nil)
}

// loadConfig reads path; parents are the files that led to it, through
// agents, to refuse a loop.
func loadConfig(path string, parents []string) (Config, error) {
	if abs, err := filepath.Abs(path); err == nil {
		if slices.Contains(parents, abs) {
			return Config{}, fmt.Errorf("agentkit: %s names itself through agents", path)
		}
		parents = append(parents, abs)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("agentkit: %w", err)
	}
	if strings.EqualFold(filepath.Ext(path), ".md") {
		if raw, err = markdownConfig(raw); err != nil {
			return Config{}, fmt.Errorf("agentkit: %s: %w", path, err)
		}
	}
	var f fileConfig
	problems, err := decodeConfig(raw, &f)
	if err != nil {
		return Config{}, fmt.Errorf("agentkit: %s: %w", path, err)
	}
	if problems = append(problems, checkConfig(&f)...); len(problems) > 0 {
		return Config{}, &ConfigError{Path: path, Problems: problems}
	}
	var subs []SubAgent
	for _, sa := range f.Agents {
		file := expandHome(expandEnv(sa.Config))
		if !filepath.IsAbs(file) {
			file = filepath.Join(filepath.Dir(path), file)
		}
		cfg, err := loadConfig(file, parents)
		if err != nil {
			return Config{}, err
		}
		subs = append(subs, SubAgent{Name: sa.Name, Description: sa.Description, Config: cfg})
	}
	return Config{
		SubAgents:      subs,
		Provider:       f.Provider,
		Model:          f.Model,
		BaseURL:        expandEnv(f.BaseURL),
		APIKey:         expandEnv(f.APIKey),
		MaxSteps:       f.MaxSteps,
		MaxToolResult:  f.MaxToolResult,
		Temperature:    f.Temperature,
		MaxTokens:      f.MaxTokens,
		PromptCache:    f.PromptCache,
		ResponseSchema: f.ResponseSchema,
		MCP:            f.MCP,
		Builtins:       f.Tools,
		Workdir:        expandHome(expandEnv(f.Workdir)),
		System:         f.System,
		ExtraBody:      f.ExtraBody,
		Timeout:        time.Duration(f.Timeout) * time.Second,
		DropReasoning:  f.DropReasoning,
		Thinking:       f.Thinking,
	}, nil
}

// markdownConfig turns a Markdown config into the JSON LoadConfig reads:
// the front matter's fields, and the body as system. Going through JSON
// keeps one set of field names and the check of unknown ones.
func markdownConfig(raw []byte) ([]byte, error) {
	text := strings.ReplaceAll(string(raw), "\r\n", "\n")
	rest, ok := strings.CutPrefix(text, "---\n")
	if !ok {
		return nil, errors.New("no front matter: the file must open with a --- line")
	}
	front, body, ok := strings.Cut(rest, "\n---\n")
	if !ok {
		front, ok = strings.CutSuffix(rest, "\n---")
		if !ok {
			return nil, errors.New("the front matter has no closing --- line")
		}
	}
	fields := map[string]any{}
	if err := yaml.Unmarshal([]byte(front), &fields); err != nil {
		return nil, fmt.Errorf("front matter: %w", err)
	}
	if body = strings.TrimSpace(body); body != "" {
		if _, ok := fields["system"]; ok {
			return nil, errors.New("system is both in the front matter and in the body")
		}
		fields["system"] = body
	}
	return json.Marshal(fields)
}

// expandHome replaces a leading ~ by the home directory.
func expandHome(s string) string {
	if s != "~" && !strings.HasPrefix(s, "~/") {
		return s
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return s
	}
	return home + s[1:]
}

// expandEnv replaces every ${VAR} in s by the environment variable VAR,
// empty when unset.
func expandEnv(s string) string {
	return placeholder.ReplaceAllStringFunc(s, func(m string) string {
		return os.Getenv(m[2 : len(m)-1])
	})
}
