package main

// The compact trace: instead of a line per tool call and per result, one
// line counting them, rewritten in place on a terminal, and "(thinking...)"
// while the model has not said anything yet. A pane stays readable through
// a long run; the detail of every call is still in the session file.

import (
	"fmt"
	"io"
	"os"
)

type compactTrace struct {
	w   io.Writer
	tty bool // rewrite the counter in place; elsewhere, print it once done

	calls, failed int
	counting      bool // the counter line is the last thing written
	thinking      bool // "(thinking...)" is the last thing written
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

// start says the model is working, on a terminal only: a log has no use for
// a line that is about to disappear.
func (c *compactTrace) start() {
	if c.tty {
		fmt.Fprint(c.w, "(thinking...)")
		c.thinking = true
	}
}

// clearThinking erases "(thinking...)" before anything else is written.
func (c *compactTrace) clearThinking() {
	if c.thinking {
		fmt.Fprint(c.w, "\r\033[K")
		c.thinking = false
	}
}

// text comes before a chunk of the model's text: the counter line, if it
// was the last thing written, is finished first.
func (c *compactTrace) text() {
	c.clearThinking()
	c.endCount()
}

func (c *compactTrace) call() {
	c.clearThinking()
	if !c.counting {
		fmt.Fprintln(c.w)
		c.counting = true
	}
	c.calls++
	c.redraw()
}

func (c *compactTrace) result(failed bool) {
	if failed {
		c.failed++
		c.redraw()
	}
}

func (c *compactTrace) redraw() {
	if c.tty {
		fmt.Fprint(c.w, "\r\033[K"+c.label())
	}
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

// done closes the turn's trace.
func (c *compactTrace) done() {
	c.clearThinking()
	c.endCount()
}
