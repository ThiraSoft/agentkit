//go:build unix

package agentkit

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
)

func jobAgent(t *testing.T) (*Agent, map[string]Tool) {
	t.Helper()
	a, err := New(context.Background(), Config{ProviderImpl: &fakeProvider{}, Builtins: []string{"bash"}, Workdir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { a.Close() })
	return a, a.local
}

func runTool(t *testing.T, tool Tool, args string) string {
	t.Helper()
	out, err := tool.Run(context.Background(), json.RawMessage(args))
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestBackgroundJobEndsWithANotice(t *testing.T) {
	a, tools := jobAgent(t)
	out := runTool(t, tools["bash"], `{"command": "echo hello; sleep 0.2; echo bye; exit 3", "background": true}`)
	if !strings.HasPrefix(out, "started job 1") {
		t.Fatalf("bash gave %q", out)
	}
	if got := runTool(t, tools["job_list"], `{}`); !strings.Contains(got, "1\trunning\techo hello") {
		t.Errorf("job_list gave %q", got)
	}
	select {
	case msg := <-a.Notifications():
		if !strings.Contains(msg.Text, "job 1 ended, exit code 3") || !strings.Contains(msg.Text, "hello\nbye") {
			t.Errorf("notice %q", msg.Text)
		}
		if msg.Summary != "background job 1 ended, exit code 3: echo hello; sleep 0.2; echo bye; exit 3" {
			t.Errorf("summary %q", msg.Summary)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no notice")
	}
	if got := runTool(t, tools["job_output"], `{"id": 1}`); !strings.Contains(got, "exit code 3") || !strings.Contains(got, "bye") {
		t.Errorf("job_output gave %q", got)
	}
	if _, err := tools["job_output"].Run(context.Background(), json.RawMessage(`{"id": 9}`)); err == nil {
		t.Error("job 9 was found")
	}
}

func TestJobKillStopsTheGroup(t *testing.T) {
	_, tools := jobAgent(t)
	runTool(t, tools["bash"], `{"command": "sleep 30 & sleep 30", "background": true}`)
	start := time.Now()
	if got := runTool(t, tools["job_kill"], `{"id": 1}`); got != "job 1 stopped" {
		t.Errorf("job_kill gave %q", got)
	}
	if time.Since(start) > 5*time.Second {
		t.Error("job_kill waited for the job")
	}
	if got := runTool(t, tools["job_output"], `{"id": 1}`); !strings.Contains(got, "killed") {
		t.Errorf("job_output gave %q", got)
	}
}

func TestCloseKillsTheJobs(t *testing.T) {
	a, tools := jobAgent(t)
	runTool(t, tools["bash"], `{"command": "sleep 30", "background": true}`)
	start := time.Now()
	a.Close()
	if time.Since(start) > 5*time.Second {
		t.Error("Close waited for the job")
	}
	if _, err := tools["bash"].Run(context.Background(), json.RawMessage(`{"command": "true", "background": true}`)); err == nil {
		t.Error("a job started after Close")
	}
}

func TestTailKeepsTheEnd(t *testing.T) {
	var tl tail
	for i := 0; i < 3000; i++ {
		tl.Write([]byte(strings.Repeat("x", 999) + "\n"))
	}
	got := tl.last(jobShow)
	if !strings.HasPrefix(got, "[") || len(got) > jobShow+40 || !strings.HasSuffix(got, "x\n") {
		t.Errorf("last gave %d bytes, starting %q", len(got), got[:40])
	}
}

func TestBackgroundTakesAStringBool(t *testing.T) {
	_, tools := jobAgent(t)
	if got := runTool(t, tools["bash"], `{"command": "true", "background": "true"}`); !strings.HasPrefix(got, "started job 1") {
		t.Errorf("bash gave %q", got)
	}
	if got := runTool(t, tools["bash"], `{"command": "echo hi", "background": "false"}`); !strings.Contains(got, "hi") {
		t.Errorf("bash gave %q", got)
	}
}

// A job whose command leaves a process holding its output still ends.
func TestJobEndsDespiteADaemon(t *testing.T) {
	a, tools := jobAgent(t)
	runTool(t, tools["bash"], `{"command": "setsid sleep 30 & echo up", "background": true}`)
	select {
	case msg := <-a.Notifications():
		if !strings.Contains(msg.Text, "up") {
			t.Errorf("notice %q", msg)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the job did not end")
	}
}

// Only the last jobs that ended are kept, with a short output.
func TestEndedJobsAreForgotten(t *testing.T) {
	a, tools := jobAgent(t)
	for i := 0; i < jobsKept+3; i++ {
		runTool(t, tools["bash"], `{"command": "head -c 100000 /dev/zero", "background": true}`)
		<-a.Notifications()
	}
	if _, err := tools["job_output"].Run(context.Background(), json.RawMessage(`{"id": 1}`)); err == nil {
		t.Error("job 1 is still kept")
	}
	got := runTool(t, tools["job_output"], fmt.Sprintf(`{"id": %d}`, jobsKept+3))
	if len(got) > jobShow+200 {
		t.Errorf("job_output gave %d bytes", len(got))
	}
}

// A sub-agent's jobs come to no Notifications: nobody would read them.
func TestSubAgentJobsDoNotNotify(t *testing.T) {
	a := newTestAgent(t, &fakeProvider{}, Config{SubAgents: []SubAgent{{
		Name: "sub", Config: Config{ProviderImpl: &fakeProvider{}, Builtins: []string{"bash"}, Workdir: t.TempDir()},
	}}})
	if a.subs[0].Notifications() != nil {
		t.Error("the sub-agent notifies")
	}
}
