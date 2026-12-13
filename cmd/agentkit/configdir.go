package main

// Where agents' files are found: -config names a file, or an agent by
// name, looked for in the working directory and then in agentkit's config
// directory, where agentkit init writes.

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// agentsDir is the directory of agents' files: $XDG_CONFIG_HOME/agentkit,
// else ~/.config/agentkit, on every system.
func agentsDir() (string, error) {
	if x := os.Getenv("XDG_CONFIG_HOME"); x != "" {
		return filepath.Join(x, "agentkit"), nil
	}
	h, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(h, ".config", "agentkit"), nil
}

// findConfig gives the file -config names: the path itself when it
// exists; else, for a name without a directory, the first of name,
// name.md and name.json in the working directory, then in agentsDir.
func findConfig(name string) (string, error) {
	if _, err := os.Stat(name); err == nil || strings.ContainsAny(name, `/\`) {
		return name, nil
	}
	dirs := []string{"."}
	if d, err := agentsDir(); err == nil {
		dirs = append(dirs, d)
	}
	for _, dir := range dirs {
		for _, file := range []string{name, name + ".md", name + ".json"} {
			p := filepath.Join(dir, file)
			if info, err := os.Stat(p); err == nil && !info.IsDir() {
				return p, nil
			}
		}
	}
	return "", fmt.Errorf("no agent %q: no %s, %s.md or %s.json in %s", name, name, name, name, strings.Join(dirs, " nor in "))
}
