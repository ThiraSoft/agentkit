package agentkit

// Background jobs: a bash command the model starts and does not wait for,
// a server or a long build. bash answers at once with the job's id;
// job_output reads what it wrote so far, job_kill stops it, and its end
// comes to the agent's Notifications.

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	jobKeep      = 1 << 20  // bytes of output a job keeps, the last ones
	jobShow      = 16 << 10 // bytes job_output gives, the last ones
	jobNotice    = 2 << 10  // bytes of output its end notice carries
	noticeBuffer = 16       // notices kept for a reader that is late
	jobWaitDelay = 2 * time.Second
	jobsKept     = 32 // ended jobs job_output can still read
)

// Notice is what a tool has to say outside a turn: the end of a background
// job of bash. Text is the message for the model, Summary a line for a
// person.
type Notice struct {
	Summary string
	Text    string
}

// jobs are the background jobs of an agent's bash.
type jobs struct {
	mu     sync.Mutex
	next   int
	m      map[int]*job
	notify chan Notice // nil: nobody is told
	closed bool
}

type job struct {
	id      int
	command string
	cmd     *exec.Cmd
	out     tail
	done    chan struct{}
	status  string // once done: "exit code N", "killed"...
}

// tail keeps the last bytes written to it.
type tail struct {
	mu    sync.Mutex
	b     []byte
	total int
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.total += len(p)
	t.b = append(t.b, p...)
	// Cut at twice the size, so that a chatty job does not copy at
	// every write.
	if len(t.b) > 2*jobKeep {
		t.b = append(t.b[:0:0], t.b[len(t.b)-jobKeep:]...)
	}
	return len(p), nil
}

// ended keeps of a job that ended only what job_output gives.
func (t *tail) ended() {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.b) > jobShow {
		t.b = append(t.b[:0:0], t.b[len(t.b)-jobShow:]...)
	}
}

// last gives the last n bytes, on a line boundary when it cuts, and says
// how many there were before.
func (t *tail) last(n int) string {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.b) <= n && t.total == len(t.b) {
		return string(t.b)
	}
	s := string(t.b)
	if len(s) > n {
		s = s[len(s)-n:]
		if i := strings.IndexByte(s, '\n'); i >= 0 && i < len(s)-1 {
			s = s[i+1:]
		}
	}
	return fmt.Sprintf("[%d bytes before]\n", t.total-len(s)) + s
}

func newJobs(notify bool) *jobs {
	j := &jobs{m: map[int]*job{}}
	if notify {
		j.notify = make(chan Notice, noticeBuffer)
	}
	return j
}

// start runs command in dir, in the background.
func (js *jobs) start(dir, command string) (*job, error) {
	js.mu.Lock()
	defer js.mu.Unlock()
	if js.closed {
		return nil, errors.New("the agent is closed")
	}
	js.next++
	j := &job{id: js.next, command: command, done: make(chan struct{})}
	j.cmd = exec.Command("sh", "-c", command)
	j.cmd.Dir = dir
	j.cmd.Stdout, j.cmd.Stderr = &j.out, &j.out
	// A process it left behind that still holds the output (a daemon)
	// does not keep the job running once sh has ended.
	j.cmd.WaitDelay = jobWaitDelay
	ownGroup(j.cmd)
	if err := j.cmd.Start(); err != nil {
		return nil, err
	}
	js.m[j.id] = j
	go js.wait(j)
	return j, nil
}

func (js *jobs) wait(j *job) {
	err := j.cmd.Wait()
	var exit *exec.ExitError
	switch {
	case err == nil:
		j.status = "exit code 0"
	case errors.As(err, &exit) && exit.ExitCode() >= 0:
		j.status = fmt.Sprintf("exit code %d", exit.ExitCode())
	case errors.As(err, &exit):
		j.status = "killed"
	default:
		j.status = err.Error()
	}
	j.out.ended()
	close(j.done)
	js.forget()
	if js.notify == nil {
		return
	}
	summary := fmt.Sprintf("background job %d ended, %s: %s", j.id, j.status, j.command)
	n := Notice{Summary: summary, Text: "[" + summary + "]\n" + j.out.last(jobNotice)}
	select {
	case js.notify <- n:
	default: // nobody reads: job_output still tells
	}
}

// forget drops the oldest ended jobs past jobsKept, so that a long session
// does not keep the output of every job it ran.
func (js *jobs) forget() {
	js.mu.Lock()
	defer js.mu.Unlock()
	var ended []int
	for id, j := range js.m {
		if j.state() != "running" {
			ended = append(ended, id)
		}
	}
	if len(ended) <= jobsKept {
		return
	}
	sort.Ints(ended)
	for _, id := range ended[:len(ended)-jobsKept] {
		delete(js.m, id)
	}
}

func (js *jobs) get(id int) (*job, error) {
	js.mu.Lock()
	defer js.mu.Unlock()
	j, ok := js.m[id]
	if !ok {
		return nil, fmt.Errorf("no job %d", id)
	}
	return j, nil
}

// state says whether j runs, or how it ended.
func (j *job) state() string {
	select {
	case <-j.done:
		return j.status
	default:
		return "running"
	}
}

// kill kills j's process group and waits a little for its end, which it
// reports.
func (j *job) kill() bool {
	killGroup(j.cmd)
	select {
	case <-j.done:
		return true
	case <-time.After(2 * jobWaitDelay):
		return false
	}
}

// closeAll kills the jobs still running and takes no more.
func (js *jobs) closeAll() {
	js.mu.Lock()
	js.closed = true
	var running []*job
	for _, j := range js.m {
		running = append(running, j)
	}
	js.mu.Unlock()
	// All are killed first, then waited for together.
	var wg sync.WaitGroup
	for _, j := range running {
		if j.state() == "running" {
			wg.Add(1)
			go func() {
				defer wg.Done()
				j.kill()
			}()
		}
	}
	wg.Wait()
}

type jobArgs struct {
	ID int `json:"id" jsonschema:"the job's id, as bash gave it"`
}

type noArgs struct{}

func (js *jobs) tools() ([]Tool, error) {
	output, err := NewTool("job_output", "Gives what a background job of bash wrote so far, its last part, and whether it still runs.", func(_ context.Context, a jobArgs) (string, error) {
		j, err := js.get(a.ID)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("job %d (%s): %s\n%s", j.id, j.command, j.state(), j.out.last(jobShow)), nil
	})
	if err != nil {
		return nil, err
	}
	kill, err := NewTool("job_kill", "Stops a background job of bash, and the processes it started.", func(_ context.Context, a jobArgs) (string, error) {
		j, err := js.get(a.ID)
		if err != nil {
			return "", err
		}
		if j.state() != "running" {
			return fmt.Sprintf("job %d had ended: %s", j.id, j.state()), nil
		}
		if !j.kill() {
			return fmt.Sprintf("job %d killed, but it has not ended yet", j.id), nil
		}
		return fmt.Sprintf("job %d stopped", j.id), nil
	})
	if err != nil {
		return nil, err
	}
	list, err := NewTool("job_list", "Lists the background jobs of bash, running or ended.", func(context.Context, noArgs) (string, error) {
		js.mu.Lock()
		all := make([]*job, 0, len(js.m))
		for _, j := range js.m {
			all = append(all, j)
		}
		js.mu.Unlock()
		if len(all) == 0 {
			return "no job", nil
		}
		sort.Slice(all, func(a, b int) bool { return all[a].id < all[b].id })
		var b strings.Builder
		for _, j := range all {
			fmt.Fprintf(&b, "%d\t%s\t%s\n", j.id, j.state(), j.command)
		}
		return b.String(), nil
	})
	if err != nil {
		return nil, err
	}
	return []Tool{output, kill, list}, nil
}
