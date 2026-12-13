package main

import (
	"os"
	"path/filepath"
	"testing"
)

// -config takes a path, or a name looked for in the working directory
// first, then in the config directory.
func TestFindConfig(t *testing.T) {
	work, config := t.TempDir(), t.TempDir()
	t.Chdir(work)
	t.Setenv("XDG_CONFIG_HOME", config)
	agents := filepath.Join(config, "agentkit")
	os.MkdirAll(agents, 0o755)
	for _, f := range []string{"bob.md", "lathe.json", "both.md"} {
		os.WriteFile(filepath.Join(agents, f), nil, 0o600)
	}
	os.WriteFile(filepath.Join(work, "both.md"), nil, 0o600)
	os.WriteFile(filepath.Join(work, "local.json"), nil, 0o600)

	for name, want := range map[string]string{
		"bob":              filepath.Join(agents, "bob.md"),
		"lathe":            filepath.Join(agents, "lathe.json"),
		"lathe.json":       filepath.Join(agents, "lathe.json"),
		"both":             "both.md",
		"local":            "local.json",
		"local.json":       "local.json",
		"sub/missing.json": "sub/missing.json", // a path is left to LoadConfig
	} {
		got, err := findConfig(name)
		if err != nil || got != want {
			t.Errorf("%s: got %q, %v; want %q", name, got, err, want)
		}
	}
	if _, err := findConfig("nobody"); err == nil {
		t.Error("nobody was found")
	}
}
