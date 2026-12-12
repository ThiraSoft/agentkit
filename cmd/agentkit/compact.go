package main

// The compact trace: instead of a line per tool call and per result, one
// line counting them, rewritten in place on a terminal. While agentkit waits
// for the model, at the start of the turn and between two steps, a braille
// spinner turns with the seconds waited, alone on its line or before the
// counter, until the model writes or calls a tool. A pane stays readable
// through a long run, and shows a model still at work; the detail of every
// call is still in the session file.

import (
	"fmt"
	"io"
	"os"
	"sync"
	"time"
)

// spinFrames turn every spinTick.
var spinFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

const spinTick = 100 * time.Millisecond

// compactTrace is written from the turn's goroutine and from the spinner's:
// mu orders them.
type compactTrace struct {
	w   io.Writer
	tty bool // rewrite the counter in place; elsewhere, print it once done
	// lines writes a line per tool call and result instead of the counter
	// (agentkit without -compact): only the spinner is shared.
	lines bool

	mu            sync.Mutex
	calls, failed int
	counting      bool      // the counter line is the last thing written
	waiting       bool      // the spinner is drawn, the model has not answered yet
	thinking      bool      // the model streams its reasoning during this wait
	since         time.Time // when the wait began
	frame         int
	stop          chan struct{} // closes the spinner's goroutine
	stopped       chan struct{}
	now           func() time.Time // time.Now, a clock in tests
}

// isTerminal reports whether w is a character device: a terminal, where a
// line can be rewritten with a carriage return.
func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func (c *compactTrace) label() string {
	s := fmt.Sprintf("[%d tool call", c.calls)
	if c.calls != 1 {
		s += "s"
	}
	if c.failed > 0 {
		s += fmt.Sprintf(", %d failed", c.failed)
	}
	return s + "]"
}

// start begins the turn's trace: on a terminal, the spinner's goroutine,
// which draws only while agentkit waits for the model.
func (c *compactTrace) start() {
	if c.now == nil {
		c.now = time.Now
	}
	if !c.tty {
		return
	}
	c.stop, c.stopped = make(chan struct{}), make(chan struct{})
	go func() {
		defer close(c.stopped)
		t := time.NewTicker(spinTick)
		defer t.Stop()
		for {
			select {
			case <-c.stop:
				return
			case <-t.C:
				c.mu.Lock()
				if c.waiting {
					c.frame++
					c.redraw()
				}
				c.mu.Unlock()
			}
		}
	}()
}

// wait says a model call begins: the spinner shows until it answers.
func (c *compactTrace) wait() {
	if !c.tty {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.waiting, c.thinking, c.since, c.frame = true, false, c.now(), 0
	c.redraw()
}

// reasoning says the model streams what it thinks: the spinner says
// "Thinking" from then on, until the wait ends.
func (c *compactTrace) reasoning() {
	if !c.tty {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.waiting && !c.thinking {
		c.thinking = true
		c.redraw()
	}
}

// answered takes the spinner off, the counter left as it was. Called with
// c.mu held.
func (c *compactTrace) answered() {
	if !c.waiting {
		return
	}
	c.waiting = false
	if c.counting {
		c.redraw()
	} else {
		fmt.Fprint(c.w, "\r\033[K")
	}
}

// text comes before a chunk of the model's text: the spinner goes, and the
// counter line, if it was the last thing written, is finished first.
func (c *compactTrace) text() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.answered()
	c.endCount()
}

func (c *compactTrace) call() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.answered()
	if !c.counting {
		fmt.Fprintln(c.w)
		c.counting = true
	}
	c.calls++
	c.redraw()
}

func (c *compactTrace) result(failed bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if failed {
		c.failed++
		c.redraw()
	}
}

// line writes a tool call's or result's line, the spinner taken off first.
func (c *compactTrace) line(s string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.answered()
	fmt.Fprint(c.w, s)
}

// redraw rewrites the line in place: the counter, if there is one, and the
// spinner with the seconds waited while agentkit waits. Called with c.mu
// held.
func (c *compactTrace) redraw() {
	if !c.tty {
		return
	}
	line := ""
	if c.counting {
		line = c.label()
	}
	if c.waiting {
		frame := spinFrames[c.frame%len(spinFrames)]
		waited := fmt.Sprintf("%ds", int(c.now().Sub(c.since).Seconds()))
		if c.thinking {
			waited = "Thinking... " + waited
		}
		if line == "" {
			line = frame + " " + waited
		} else {
			line = frame + " " + line + " · " + waited
		}
	}
	fmt.Fprint(c.w, "\r\033[K"+line)
}

// endCount finishes the counter line: a newline on a terminal, where it is
// already drawn, the line itself elsewhere.
func (c *compactTrace) endCount() {
	if !c.counting {
		return
	}
	if c.tty {
		fmt.Fprintln(c.w)
	} else {
		fmt.Fprintln(c.w, c.label())
	}
	c.counting = false
}

// done closes the turn's trace and stops the spinner.
func (c *compactTrace) done() {
	if c.stop != nil {
		close(c.stop)
		<-c.stopped
		c.stop = nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.answered()
	c.endCount()
}
