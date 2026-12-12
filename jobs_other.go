//go:build !unix

package agentkit

import "os/exec"

func ownGroup(*exec.Cmd) {}

// killGroup kills the process alone: its children may live on.
func killGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		cmd.Process.Kill()
	}
}
