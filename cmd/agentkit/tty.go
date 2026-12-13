package main

// The REPL on a terminal: the line being typed stays on the last row while
// the answer scrolls above it, so that a message can be written while the
// agent works. Enter while it works queues the message for the turn under
// way (Conversation.Queue); Alt-Enter cuts the turn and sends the message
// now, with whatever was queued and not sent; Ctrl-C cuts the turn and
// gives back what was queued, to edit.

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"golang.org/x/term"
)

const ttyHelp = "while the agent works, Enter queues a message, Alt-Enter sends it now, Ctrl-C cuts the turn"

// screen is the terminal: the rows above the last scroll, the last holds
// the line being typed. Every write goes through it, so that the line is
// drawn again after each one.
type screen struct {
	mu         sync.Mutex
	w          io.Writer
	rows, cols int
	line       []rune
	note       string // said before the line, such as how many are queued
	lineStart  bool   // the output is at the start of a row
	closed     bool   // the terminal is given back: writes go through as they are
}

func newScreen(w io.Writer, rows, cols int) *screen {
	s := &screen{w: w, lineStart: true}
	s.mu.Lock()
	defer s.mu.Unlock()
	// A row for the line: what is on the last one goes up first. The
	// terminal's cursor, left where the output goes on, is hidden: draw
	// shows one at the end of the line. A paste comes bracketed, to be
	// told from typing.
	fmt.Fprint(s.w, "\r\n\x1b[?25l\x1b[?2004h")
	s.setRegion(rows, cols)
	// The cursor, on the last row, goes to the last of the region.
	fmt.Fprintf(s.w, "\x1b[%d;1H", s.rows-1)
	s.draw()
	return s
}

// resize sets the scroll region to all rows but the last, for a terminal
// of that size, and draws the line again.
func (s *screen) resize(rows, cols int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	old := s.rows
	// The cursor stays where the output goes on; a terminal grown leaves
	// the line's old row inside the region, which is cleared.
	fmt.Fprint(s.w, "\x1b7")
	if rows > old {
		fmt.Fprintf(s.w, "\x1b[%d;1H\x1b[2K", old)
	}
	s.setRegion(rows, cols)
	fmt.Fprint(s.w, "\x1b8")
	s.draw()
}

// setRegion sets the scroll region to all rows but the last. It moves the
// cursor home. Called with s.mu held.
func (s *screen) setRegion(rows, cols int) {
	s.rows, s.cols = max(rows, 3), max(cols, 10)
	fmt.Fprintf(s.w, "\x1b[1;%dr", s.rows-1)
}

// Write writes p above the line, a newline taking the cursor back to the
// start of the row as the terminal, raw, does not.
func (s *screen) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(p) == 0 {
		return 0, nil
	}
	// Once closed, or for a status report (OSC), which shows nothing: as
	// it is, the line not drawn again.
	if s.closed || bytes.HasPrefix(p, []byte("\x1b]")) {
		return s.w.Write(p)
	}
	text := strings.ReplaceAll(strings.ReplaceAll(string(p), "\r\n", "\n"), "\n", "\r\n")
	if _, err := io.WriteString(s.w, text); err != nil {
		return 0, err
	}
	s.lineStart = p[len(p)-1] == '\n'
	s.draw()
	return len(p), nil
}

// say writes a line of its own above the line being typed.
func (s *screen) say(text string) {
	s.mu.Lock()
	start := s.lineStart
	s.mu.Unlock()
	if !start {
		text = "\n" + text
	}
	fmt.Fprintln(s, text)
}

// draw writes the line on the last row, the cursor left where the output
// goes on. Called with s.mu held.
func (s *screen) draw() {
	if s.closed {
		return
	}
	prefix := "> "
	if s.note != "" {
		prefix = "\x1b[2m(" + s.note + ")\x1b[0m > "
	}
	room := s.cols - 4 - utf8.RuneCountInString(s.note)
	if s.note != "" {
		room -= 3
	}
	line := s.line
	if room < 1 {
		room = 1
	}
	if len(line) > room {
		line = line[len(line)-room:]
	}
	shown := strings.ReplaceAll(string(line), "\n", "⏎")
	fmt.Fprintf(s.w, "\x1b7\x1b[%d;1H\x1b[2K%s%s\x1b[7m \x1b[0m\x1b8", s.rows, prefix, shown)
}

// edit changes the line being typed and draws it.
func (s *screen) edit(f func(line []rune) []rune) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.line = f(s.line)
	s.draw()
}

func (s *screen) take() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	line := string(s.line)
	s.line = nil
	s.draw()
	return line
}

func (s *screen) setNote(note string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.note = note
	s.draw()
}

// close gives the terminal its whole height back, the cursor below
// everything.
func (s *screen) close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	fmt.Fprintf(s.w, "\x1b[?2004l\x1b[r\x1b[%d;1H\x1b[2K\x1b[?25h", s.rows)
}

// empty tells whether nothing is typed.
func (s *screen) empty() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.line) == 0
}

// key is what a keypress does to the REPL.
type key int

const (
	keyNone key = iota
	keyEnter
	keyNow // Alt-Enter
	keyCancel
	keyEOF
)

// keys turns what the terminal sends into edits of the line and keys.
type keys struct {
	pending []byte
	paste   bool // inside a bracketed paste: a newline is text
}

// lone tells whether an escape alone waits for what follows: if nothing
// comes soon, the loop drops it with flush.
func (k *keys) lone() bool { return len(k.pending) == 1 && k.pending[0] == 0x1b }

func (k *keys) flush() { k.pending = k.pending[:0] }

func insert(s *screen, r rune) { s.edit(func(l []rune) []rune { return append(l, r) }) }

// feed reads b, edits the line through s, and calls on for each key, in
// the order typed: the line a key sees is what was typed before it.
func (k *keys) feed(b []byte, s *screen, on func(key)) {
	k.pending = append(k.pending, b...)
	p := k.pending
	for len(p) > 0 {
		c := p[0]
		switch {
		case (c == '\r' || c == '\n') && k.paste:
			insert(s, '\n')
			p = p[1:]
		case c == '\r' || c == '\n':
			on(keyEnter)
			p = p[1:]
		case c == 3: // Ctrl-C
			on(keyCancel)
			p = p[1:]
		case c == 4: // Ctrl-D
			on(keyEOF)
			p = p[1:]
		case c == 21: // Ctrl-U
			s.edit(func([]rune) []rune { return nil })
			p = p[1:]
		case c == 23: // Ctrl-W
			s.edit(deleteWord)
			p = p[1:]
		case c == 127 || c == 8:
			s.edit(func(l []rune) []rune {
				if len(l) > 0 {
					return l[:len(l)-1]
				}
				return l
			})
			p = p[1:]
		case c == 0x1b:
			if len(p) < 2 {
				// An escape alone: wait for what follows, if anything.
				k.pending = append(k.pending[:0], p...)
				return
			}
			switch p[1] {
			case '\r', '\n':
				on(keyNow)
				p = p[2:]
			case '[', 'O':
				// A sequence (arrows, function keys): skipped, up to its
				// final byte.
				i := 2
				for i < len(p) && (p[i] < 0x40 || p[i] > 0x7e) {
					i++
				}
				if i == len(p) {
					k.pending = append(k.pending[:0], p...)
					return
				}
				switch string(p[2 : i+1]) {
				case "200~":
					k.paste = true
				case "201~":
					k.paste = false
				}
				p = p[i+1:]
			default:
				p = p[2:]
			}
		case c == '\t' && k.paste:
			insert(s, '\t')
			p = p[1:]
		case c < 0x20:
			p = p[1:]
		default:
			if !utf8.FullRune(p) {
				k.pending = append(k.pending[:0], p...)
				return
			}
			r, n := utf8.DecodeRune(p)
			insert(s, r)
			p = p[n:]
		}
	}
	k.pending = k.pending[:0]
}

// isCommand tells a slash command from a message that starts with a
// slash, a path for instance.
func isCommand(line string) bool {
	switch line {
	case "/help", "/quit", "/exit", "/usage", "/tools", "/reset":
		return true
	}
	return false
}

// item is a message for the model: typed, or the notice of a background
// job, which summary shows.
type item struct {
	text, summary string
}

func (it item) show(s *screen) {
	if it.summary != "" {
		s.say("\x1b[2m[" + it.summary + "]\x1b[0m")
		return
	}
	s.say("\x1b[1m> " + it.text + "\x1b[0m")
}

func texts(items []item) string {
	t := make([]string, len(items))
	for i, it := range items {
		t[i] = it.text
	}
	return strings.Join(t, "\n\n")
}

// giveBack puts what was typed among items before the line being typed,
// and gives the notices, which do not go back to the line.
func giveBack(s *screen, items []item) (notices []item) {
	var typed []string
	for _, it := range items {
		if it.summary != "" {
			notices = append(notices, it)
		} else {
			typed = append(typed, it.text)
		}
	}
	if len(typed) > 0 {
		s.edit(func(l []rune) []rune {
			if len(l) > 0 {
				typed = append(typed, string(l))
			}
			return []rune(strings.Join(typed, " "))
		})
	}
	return notices
}

func deleteWord(l []rune) []rune {
	i := len(l)
	for i > 0 && l[i-1] == ' ' {
		i--
	}
	for i > 0 && l[i-1] != ' ' {
		i--
	}
	return l[:i]
}

// runTTY is the REPL on a terminal in raw mode: in gives what is typed, s
// shows the rest. r.out and r.errOut must write to s.
func (r *repl) runTTY(in io.Reader, s *screen) error {
	input := make(chan []byte)
	readErr := make(chan error, 1)
	go func() {
		buf := make([]byte, 4096)
		for {
			n, err := in.Read(buf)
			if n > 0 {
				input <- append([]byte(nil), buf[:n]...)
			}
			if err != nil {
				readErr <- err
				return
			}
		}
	}()

	type ended struct {
		ok     bool
		unsent []string
	}
	var (
		done    chan ended
		cancel  context.CancelFunc
		pending []item                // messages for after the turn, as it would take no more
		now     []item                // messages to send once the turn is cut
		held    []item                // notices that go with the next message sent
		cut     bool                  // Ctrl-C cut the turn: what is left goes back to the line
		notices = map[string]string{} // the text of each notice queued, to its summary
	)
	// inTurn are the messages the turn under way took and has not sent:
	// the loop adds to it, the turn's goroutine takes from it, both under
	// inTurnMu, which the loop holds across Queue so that a message the
	// turn takes at once is there to be shown.
	var inTurnMu sync.Mutex
	var inTurn []item
	queue := func(it item) bool {
		inTurnMu.Lock()
		defer inTurnMu.Unlock()
		if !r.conv.Queue(it.text) {
			return false
		}
		inTurn = append(inTurn, it)
		if r.sess != nil && it.summary == "" {
			r.sess.queueOp("enqueue", it.text) // the transcript is for a terminal to show: a failure there stops nothing
		}
		return true
	}
	showQueue := func() {
		inTurnMu.Lock()
		n := len(inTurn) + len(pending)
		inTurnMu.Unlock()
		switch {
		case done == nil:
			s.setNote("")
		case n == 0:
			s.setNote("working")
		default:
			s.setNote(fmt.Sprintf("working, %d queued", n))
		}
	}
	// The turn shows, from its goroutine, what it sent of the queue, and
	// tells the loop to count again.
	sent := make(chan struct{}, 1)
	r.onQueued = func(joined string) {
		inTurnMu.Lock()
		taken := inTurn
		inTurn = nil
		inTurnMu.Unlock()
		var typed []string
		for _, it := range taken {
			it.show(s)
			if it.summary == "" {
				typed = append(typed, it.text)
			}
		}
		if r.sess != nil {
			r.sess.deliver(typed, joined)
		}
		select {
		case sent <- struct{}{}:
		default:
		}
	}
	start := func(items ...item) {
		items = append(held, items...)
		held = nil
		for _, it := range items {
			it.show(s)
		}
		text := texts(items)
		ctx, c := context.WithCancel(context.Background())
		cancel = c
		r.turnCtx = func() (context.Context, context.CancelFunc) { return ctx, c }
		d := make(chan ended, 1)
		done = d
		showQueue()
		go func() {
			ok := r.send(text)
			d <- ended{ok, r.unsent}
		}()
	}
	// stop cuts the turn under way and waits for its end, a few seconds
	// at most, before leaving.
	stop := func() {
		if done == nil {
			return
		}
		cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
		}
	}
	// slash runs a command; those that touch the conversation or its
	// counts wait for the turn to end.
	slash := func(line string) (quit bool) {
		switch line {
		case "/help":
			fmt.Fprintln(r.errOut, help)
			fmt.Fprintln(r.errOut, ttyHelp)
			return false
		case "/quit", "/exit", "/tools":
			return r.command(line)
		}
		if done != nil {
			fmt.Fprintln(r.errOut, "(wait for the turn to end, or Ctrl-C)")
			return false
		}
		return r.command(line)
	}

	fmt.Fprintln(r.errOut, "\x1b[2m("+ttyHelp+")\x1b[0m")
	var k keys
	var escape <-chan time.Time // an escape alone, dropped when it fires
	for {
		select {
		case b := <-input:
			quit := false
			k.feed(b, s, func(key key) {
				if quit {
					return
				}
				switch key {
				case keyEnter, keyNow:
					line := strings.TrimSpace(s.take())
					it := item{text: line}
					switch {
					case line == "":
					case isCommand(line):
						quit = slash(line)
					case done == nil:
						start(it)
					case key == keyNow:
						now = append(now, it)
						cancel()
					case queue(it):
					default:
						pending = append(pending, it)
					}
					showQueue()
				case keyCancel:
					switch {
					case done != nil:
						cut = true
						cancel()
					case len(s.take()) == 0:
						quit = true
					}
				case keyEOF:
					quit = done == nil && s.empty()
				}
			})
			if quit {
				stop()
				return nil
			}
			escape = nil
			if k.lone() {
				escape = time.After(50 * time.Millisecond)
			}
		case <-escape:
			k.flush()
			escape = nil
		case n := <-r.agent.Notifications():
			it := item{text: n.Text, summary: n.Summary}
			notices[n.Text] = n.Summary
			switch {
			case done == nil:
				start(it)
			case queue(it):
			default:
				pending = append(pending, it)
			}
			showQueue()
		case <-sent:
			showQueue()
		case e := <-done:
			done, cancel = nil, nil
			inTurnMu.Lock()
			inTurn = nil
			inTurnMu.Unlock()
			var left []item
			var unsent []string // typed, written as queued in the transcript
			for _, t := range e.unsent {
				left = append(left, item{text: t, summary: notices[t]})
				if notices[t] == "" {
					unsent = append(unsent, t)
				}
			}
			left = append(left, pending...)
			pending = nil
			// restart sends again what the turn did not: the transcript
			// tells that the queued messages reached the model, in the
			// message that starts the next turn.
			restart := func(items []item) {
				if r.sess != nil && len(unsent) > 0 {
					r.sess.deliver(unsent, texts(append(append([]item(nil), held...), items...)))
				}
				start(items...)
			}
			switch {
			case len(now) > 0:
				restart(append(left, now...))
				now = nil
			case len(left) > 0 && e.ok && !cut:
				restart(left)
			case len(left) > 0:
				// Cut or failed: what was typed goes back to the line,
				// the notices wait for the next message.
				if r.sess != nil {
					for _, t := range unsent {
						r.sess.queueOp("remove", t)
					}
				}
				held = append(held, giveBack(s, left)...)
			}
			cut = false
			for t := range notices {
				delete(notices, t)
			}
			showQueue()
		case err := <-readErr:
			stop()
			if err == io.EOF {
				return nil
			}
			return err
		}
	}
}

// runTerminal puts the terminal in raw mode and runs r on it; setRestore
// gets what gives the terminal back, for a signal that ends the process.
func runTerminal(r *repl, setRestore func(func())) error {
	fd := int(os.Stdin.Fd())
	cols, rows, err := term.GetSize(int(os.Stdout.Fd()))
	if err != nil {
		return err
	}
	old, err := term.MakeRaw(fd)
	if err != nil {
		return err
	}
	s := newScreen(os.Stdout, rows, cols)
	var once sync.Once
	restore := func() {
		once.Do(func() {
			s.close()
			term.Restore(fd, old)
		})
	}
	setRestore(restore)
	defer restore()

	stop := onResize(func() {
		if c, h, err := term.GetSize(int(os.Stdout.Fd())); err == nil {
			s.resize(h, c)
		}
	})
	defer stop()

	r.out, r.errOut = s, s
	if r.status != nil {
		r.status = s
	}
	return r.runTTY(os.Stdin, s)
}
