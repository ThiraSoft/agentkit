package agentkit

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeConfig(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "agent.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadConfig(t *testing.T) {
	t.Setenv("AK_TEST_KEY", "secret")
	t.Setenv("AK_TEST_HOST", "localhost:8080")
	path := writeConfig(t, `{
		"provider": "openai-compat",
		"model": "local",
		"baseURL": "http://${AK_TEST_HOST}/v1",
		"apiKey": "${AK_TEST_KEY}",
		"maxSteps": 7,
		"maxToolResult": 1024,
		"temperature": 0.5,
		"maxTokens": 256,
		"promptCache": true,
		"responseSchema": {"type": "object"},
		"mcp": [{"name": "files", "transport": "stdio", "command": "${HOME}/bin/files-mcp"}]
	}`)
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Provider != "openai-compat" || cfg.Model != "local" || cfg.BaseURL != "http://localhost:8080/v1" || cfg.APIKey != "secret" {
		t.Fatalf("provider fields %+v", cfg)
	}
	if cfg.MaxSteps != 7 || cfg.MaxToolResult != 1024 || cfg.Temperature == nil || *cfg.Temperature != 0.5 || cfg.MaxTokens != 256 || !cfg.PromptCache {
		t.Fatalf("options %+v", cfg)
	}
	if string(cfg.ResponseSchema) != `{"type": "object"}` {
		t.Fatalf("ResponseSchema %s", cfg.ResponseSchema)
	}
	// ${VAR} in mcp is left to mcp.Dial, which expands it when it connects.
	if len(cfg.MCP) != 1 || cfg.MCP[0].Command != "${HOME}/bin/files-mcp" {
		t.Fatalf("mcp %+v", cfg.MCP)
	}
}

func TestLoadConfigRefuses(t *testing.T) {
	cases := map[string]string{
		"unknown field": `{"provider": "gemini", "modle": "x"}`,
		"no provider":   `{"model": "x"}`,
		"not JSON":      `{`,
		"two objects":   `{"provider": "gemini", "model": "m"} {"provider": "openai"}`,
	}
	for name, content := range cases {
		if _, err := LoadConfig(writeConfig(t, content)); err == nil || !strings.HasPrefix(err.Error(), "agentkit: ") {
			t.Errorf("%s: err %v", name, err)
		}
	}
	if _, err := LoadConfig(filepath.Join(t.TempDir(), "absent.json")); err == nil {
		t.Error("a missing file was read")
	}
}

func TestLoadConfigTools(t *testing.T) {
	t.Setenv("HOME", "/home/someone")
	t.Setenv("AK_TEST_REPO", "src/repo")
	cfg, err := LoadConfig(writeConfig(t, `{
		"provider": "gemini",
		"model": "m",
		"tools": ["read_file", "bash"],
		"workdir": "~/${AK_TEST_REPO}",
		"system": "Be brief.",
		"extraBody": {"top_p": 0.8},
		"timeout": 1800,
		"dropReasoning": true,
		"thinking": false
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(cfg.Builtins, ",") != "read_file,bash" || cfg.Workdir != "/home/someone/src/repo" || cfg.System != "Be brief." || cfg.ExtraBody["top_p"] != 0.8 || cfg.Timeout != 30*time.Minute || !cfg.DropReasoning || cfg.Thinking == nil || *cfg.Thinking {
		t.Fatalf("%+v", cfg)
	}
	cfg, err = LoadConfig(writeConfig(t, `{"provider": "gemini", "model": "m"}`))
	if err != nil || cfg.Builtins != nil || cfg.Workdir != "" {
		t.Fatalf("%+v %v", cfg, err)
	}
}

// The example in the repository stays a config LoadConfig reads, with tools
// New knows.
func TestExampleImplementer(t *testing.T) {
	cfg, err := LoadConfig("examples/implementer.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Builtins) == 0 || cfg.System == "" {
		t.Fatalf("%+v", cfg)
	}
	if _, err := BuiltinTools(t.TempDir(), cfg.Builtins); err != nil {
		t.Fatal(err)
	}
}

// Every problem of a config is told at once, each by its field's name.
func TestLoadConfigProblems(t *testing.T) {
	_, err := LoadConfig(writeConfig(t, `{
		"provider": "openai-compat",
		"modle": "x",
		"maxSteps": "many",
		"temperature": 3,
		"tools": ["read_file", "rm"],
		"mcp": [{"name": "web", "transport": "pigeon"}, {"transport": "stdio"}]
	}`))
	var ce *ConfigError
	if !errors.As(err, &ce) {
		t.Fatalf("err %v", err)
	}
	want := []string{
		"maxSteps: expected an integer, got string",
		"modle: unknown field (model?)",
		"baseURL: missing, openai-compat needs the server's address",
		`tools: no built-in tool "rm"`,
		`mcp "web": unknown transport "pigeon"`,
		"mcp[1]: name missing",
		"mcp[1]: command missing",
		"temperature: 3 is out of 0 to 2",
	}
	for _, w := range want {
		if !strings.Contains(err.Error(), w) {
			t.Errorf("%q lacks %q", err, w)
		}
	}
	if len(ce.Problems) != len(want) {
		t.Errorf("%d problems, want %d:\n%s", len(ce.Problems), len(want), err)
	}
	if _, err := LoadConfig(writeConfig(t, `{"provider": "anthropic"}`)); err == nil || !strings.Contains(err.Error(), "model: missing") {
		t.Errorf("no model: %v", err)
	}
	if _, err := LoadConfig(writeConfig(t, `{"provider": "claude", "model": "m"}`)); err == nil || !strings.Contains(err.Error(), `provider: unknown "claude"`) {
		t.Errorf("unknown provider: %v", err)
	}
}

func TestLoadConfigSubAgents(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	write("impl.md", "---\nprovider: llamacpp\n---\n\nYou implement.\n")
	main := write("main.json", `{"provider": "llamacpp", "agents": [{"name": "impl", "description": "codes", "config": "impl.md"}]}`)
	cfg, err := LoadConfig(main)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.SubAgents) != 1 {
		t.Fatalf("sub-agents %+v", cfg.SubAgents)
	}
	sa := cfg.SubAgents[0]
	if sa.Name != "impl" || sa.Description != "codes" || sa.Config.Provider != "llamacpp" || sa.Config.System != "You implement." {
		t.Errorf("sub-agent %+v", sa)
	}

	loop := write("loop.json", `{"provider": "llamacpp", "agents": [{"name": "me", "config": "loop.json"}]}`)
	if _, err := LoadConfig(loop); err == nil || !strings.Contains(err.Error(), "names itself") {
		t.Errorf("loop: got %v", err)
	}
	bad := write("bad.json", `{"provider": "llamacpp", "agents": [{"description": "x"}]}`)
	_, err = LoadConfig(bad)
	if err == nil || !strings.Contains(err.Error(), "agents[0]: name missing") || !strings.Contains(err.Error(), "config missing") {
		t.Errorf("bad: got %v", err)
	}
}
