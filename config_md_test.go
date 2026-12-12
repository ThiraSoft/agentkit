package agentkit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A Markdown config keeps the settings in a YAML front matter and the
// system prompt in the body, as written.
func TestLoadConfigMarkdown(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	t.Setenv("AK_TEST_URL", "http://h:1/v1")
	p := write("nova.md", `---
provider: openai-compat
model: m
baseURL: ${AK_TEST_URL}
temperature: 0.4
maxSteps: 64
timeout: 30
tools: [read_file, bash]
mcp:
  - name: web
    transport: stdio
    command: /bin/web
extraBody:
  top_k: 20
  chat_template_kwargs: {enable_thinking: false}
responseSchema:
  type: object
---

# Nova

Tu es Nova.

- courte
`)
	cfg, err := LoadConfig(p)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Provider != "openai-compat" || cfg.Model != "m" || cfg.BaseURL != "http://h:1/v1" || *cfg.Temperature != 0.4 ||
		cfg.MaxSteps != 64 || cfg.Timeout.Seconds() != 30 || strings.Join(cfg.Builtins, ",") != "read_file,bash" ||
		len(cfg.MCP) != 1 || cfg.MCP[0].Command != "/bin/web" {
		t.Fatalf("cfg %+v", cfg)
	}
	if kw, _ := cfg.ExtraBody["chat_template_kwargs"].(map[string]any); kw["enable_thinking"] != false || cfg.ExtraBody["top_k"] != 20.0 {
		t.Fatalf("extraBody %#v", cfg.ExtraBody)
	}
	if string(cfg.ResponseSchema) != `{"type":"object"}` {
		t.Fatalf("responseSchema %s", cfg.ResponseSchema)
	}
	if cfg.System != "# Nova\n\nTu es Nova.\n\n- courte" {
		t.Fatalf("system %q", cfg.System)
	}

	for name, s := range map[string]string{
		"nofront.md": "Tu es Nova.\n",
		"open.md":    "---\nprovider: openai\nTu es Nova.\n",
		"unknown.md": "---\nprovider: openai\nmodle: x\n---\nhi\n",
		"twice.md":   "---\nprovider: openai\nsystem: a\n---\nb\n",
		"noprov.md":  "---\nmodel: x\n---\nhi\n",
	} {
		if _, err := LoadConfig(write(name, s)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// The system prompt may be in the front matter when the body is empty;
	// Windows line ends are read too.
	cfg, err = LoadConfig(write("crlf.md", "---\r\nprovider: openai\r\nmodel: m\r\nsystem: short\r\n---\r\n"))
	if err != nil || cfg.System != "short" {
		t.Fatalf("cfg %+v, err %v", cfg, err)
	}
}
