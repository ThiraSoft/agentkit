//go:build unix

package agentkit

import (
	"os/exec"
	"syscall"
)

// ownGroup makes cmd the leader of a process group, so that killGroup
// reaches what it starts too.
func ownGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func killGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}
