package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ThiraSoft/agentkit"
)

// The template of each provider loads once its model (and the address of
// an openai-compat server) is filled in, with the provider set, nothing
// else, and the name in the system prompt. As written, it says what to
// fill in.
func TestAgentTemplate(t *testing.T) {
	dir := t.TempDir()
	for _, p := range initProviders {
		path := dir + "/" + p.name + ".md"
		tpl := agentTemplate("Nova", p)
		os.WriteFile(path, []byte(tpl), 0o644)
		if _, err := agentkit.LoadConfig(path); slices.Contains(needsModelOrURL, p.name) && err == nil {
			t.Errorf("%s: an empty template loads", p.name)
		}
		tpl = strings.Replace(tpl, `model: ""`, `model: "m"`, 1)
		if p.name == "openai-compat" {
			tpl = strings.Replace(tpl, "# baseURL: http://localhost:8000/v1", "baseURL: http://localhost:8000/v1", 1)
		}
		os.WriteFile(path, []byte(tpl), 0o644)
		cfg, err := agentkit.LoadConfig(path)
		if err != nil {
			t.Fatalf("%s: %v", p.name, err)
		}
		if p.name == "openai-compat" {
			cfg.BaseURL = ""
		}
		if cfg.Provider != p.name || cfg.Model != "m" || cfg.BaseURL != "" || len(cfg.Builtins) != 0 || cfg.Temperature != nil || cfg.System != "You are Nova." {
			t.Errorf("%s: %+v", p.name, cfg)
		}
	}
}

// init writes <name>.md here, and refuses to write it again.
func TestRunInit(t *testing.T) {
	t.Chdir(t.TempDir())
	config := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", config)
	var out bytes.Buffer
	if err := runInit([]string{"-provider", "ollama", "Nova"}, strings.NewReader(""), &out); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(config, "agentkit", "Nova.md"))
	if err != nil || !strings.HasPrefix(string(raw), "---\nprovider: ollama\n") {
		t.Fatalf("Nova.md: %q, %v", raw, err)
	}
	if err := runInit([]string{"-provider", "ollama", "Nova"}, strings.NewReader(""), &out); err == nil || !strings.Contains(err.Error(), "exists") {
		t.Fatalf("written twice: %v", err)
	}
	for _, args := range [][]string{
		{"-provider", "nope", "X"},
		{"-provider", "ollama", "a/b"},
		{"-provider", "ollama"}, // no name, not a terminal
		{"Y"},                   // no provider, not a terminal
		{"-provider", "ollama", "A", "B"},
	} {
		if err := runInit(args, strings.NewReader(""), &out); err == nil {
			t.Errorf("%q: no error", args)
		}
	}
}

// The selector moves with the arrows and j, k, wraps around, and picks on
// enter; q cancels.
func TestSelector(t *testing.T) {
	var out bytes.Buffer
	s := &selector{n: len(initProviders), out: &out}
	for _, k := range []string{"\x1b[B", "j", "\x1b[A", "k", "k"} {
		if done, cancel := s.keys([]byte(k)); done || cancel {
			t.Fatalf("%q ended the selection", k)
		}
	}
	if s.at != len(initProviders)-1 {
		t.Fatalf("at %d, want %d", s.at, len(initProviders)-1)
	}
	if done, _ := s.keys([]byte("\r")); !done {
		t.Fatal("enter did not pick")
	}
	// Several keys in one read, as a terminal sends them when typed fast.
	s.at = 0
	if done, _ := s.keys([]byte("\x1b[B\x1b[B\x1bOBj\r")); !done || s.at != 4 {
		t.Fatalf("burst: done %v, at %d, want 4", done, s.at)
	}
	if _, cancel := s.keys([]byte("q")); !cancel {
		t.Fatal("q did not cancel")
	}
}

// needsModelOrURL are the providers whose template does not load as written.
var needsModelOrURL = []string{"anthropic", "openai", "gemini", "mistral", "ollama", "openai-compat"}

// The baseURL a template shows in a comment is the provider's own default,
// so that uncommenting it changes nothing.
func TestTemplateBaseURLs(t *testing.T) {
	want := map[string]string{
		"anthropic": "https://api.anthropic.com/v1",
		"openai":    "https://api.openai.com/v1",
		"gemini":    "https://generativelanguage.googleapis.com/v1beta",
		"mistral":   "https://api.mistral.ai/v1",
		"ollama":    "http://localhost:11434",
		"llamacpp":  "http://localhost:8080/v1",
	}
	for _, p := range initProviders {
		if w, ok := want[p.name]; ok && p.baseURL != w {
			t.Errorf("%s: %s, want %s", p.name, p.baseURL, w)
		}
	}
}
