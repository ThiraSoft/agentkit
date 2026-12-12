package main

// The REPL on a terminal: the line being typed stays on the last row while
// the answer scrolls above it, so that a message can be written while the
// agent works. Enter while it works queues the message for the turn under
// way (Conversation.Queue); Alt-Enter cuts the turn and sends the message
// now, with whatever was queued and not sent; Ctrl-C cuts the turn and
// gives back what was queued, to edit.

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"unicode/utf8"

	"golang.org/x/term"
)

// noticePrefix opens the notice of a background job's end.
const noticePrefix = "[background job "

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
}

func newScreen(w io.Writer, rows, cols int) *screen {
	s := &screen{w: w, lineStart: true}
	s.mu.Lock()
	defer s.mu.Unlock()
	// A row for the line: what is on the last one goes up first. The
	// terminal's cursor, left where the output goes on, is hidden: draw
	// shows one at the end of the line.
	fmt.Fprint(s.w, "\r\n\x1b[?25l")
	s.resizeLocked(rows, cols)
	return s
}

// resize sets the scroll region to all rows but the last, for a terminal
// of that size, and draws the line again.
func (s *screen) resize(rows, cols int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.resizeLocked(rows, cols)
}

func (s *screen) resizeLocked(rows, cols int) {
	s.rows, s.cols = max(rows, 3), max(cols, 10)
	// Setting the region moves the cursor home: it goes back to the last
	// row of the region, where the output goes on.
	fmt.Fprintf(s.w, "\x1b7\x1b[1;%dr\x1b8\x1b[%d;1H", s.rows-1, s.rows-1)
	s.draw()
}

// Write writes p above the line, a newline taking the cursor back to the
// start of the row as the terminal, raw, does not.
func (s *screen) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(p) == 0 {
		return 0, nil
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
	fmt.Fprintf(s.w, "\x1b7\x1b[%d;1H\x1b[2K%s%s\x1b[7m \x1b[0m\x1b8", s.rows, prefix, string(line))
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
	fmt.Fprintf(s.w, "\x1b[r\x1b[%d;1H\x1b[2K\x1b[?25h", s.rows)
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
}

// feed reads b, edits the line through s, and calls on for each key, in
// the order typed: the line a key sees is what was typed before it.
func (k *keys) feed(b []byte, s *screen, on func(key)) {
	k.pending = append(k.pending, b...)
	p := k.pending
	for len(p) > 0 {
		c := p[0]
		switch {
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
				p = p[i+1:]
			default:
				p = p[2:]
			}
		case c < 0x20:
			p = p[1:]
		default:
			if !utf8.FullRune(p) {
				k.pending = append(k.pending[:0], p...)
				return
			}
			r, n := utf8.DecodeRune(p)
			s.edit(func(l []rune) []rune { return append(l, r) })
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

// echo shows the messages sent to the model: what was typed in bold, the
// notice of a background job by its first line, dim.
func echo(s *screen, text string) {
	for _, part := range strings.Split(text, "\n\n") {
		if strings.HasPrefix(part, noticePrefix) {
			first, _, _ := strings.Cut(part, "\n")
			s.say("\x1b[2m" + first + "\x1b[0m")
			continue
		}
		s.say("\x1b[1m> " + part + "\x1b[0m")
	}
}

// giveBack puts the messages left before the line being typed.
func giveBack(left []string, line []rune) []rune {
	if len(line) > 0 {
		left = append(left, string(line))
	}
	return []rune(strings.Join(left, " "))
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
		queued  int      // messages the turn under way took
		pending []string // messages for after it, as it would take no more
		now     []string // messages to send once the turn is cut
		cut     bool     // Ctrl-C cut the turn: what is left goes back to the line
	)
	showQueue := func() {
		switch n := queued + len(pending); {
		case done == nil:
			s.setNote("")
		case n == 0:
			s.setNote("working")
		default:
			s.setNote(fmt.Sprintf("working, %d queued", n))
		}
	}
	// The turn tells, from its goroutine, that it sent what it took.
	sent := make(chan struct{}, 1)
	r.onQueued = func(text string) {
		echo(s, text)
		select {
		case sent <- struct{}{}:
		default:
		}
	}
	start := func(text string) {
		echo(s, text)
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
	// slash runs a command; those that touch the conversation wait for
	// the turn to end.
	slash := func(line string) (quit bool) {
		switch line {
		case "/help":
			fmt.Fprintln(r.errOut, help)
			fmt.Fprintln(r.errOut, ttyHelp)
			return false
		case "/quit", "/exit", "/usage", "/tools":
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
					switch {
					case line == "":
					case isCommand(line):
						if slash(line) {
							if cancel != nil {
								cancel()
							}
							quit = true
						}
					case done == nil:
						start(line)
					case key == keyNow:
						now = append(now, line)
						cancel()
					case r.conv.Queue(line):
						queued++
					default:
						pending = append(pending, line)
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
					if done == nil {
						s.mu.Lock()
						empty := len(s.line) == 0
						s.mu.Unlock()
						if empty {
							quit = true
						}
					}
				}
			})
			if quit {
				return nil
			}
		case note := <-r.agent.Notifications():
			switch {
			case done == nil:
				start(note)
			case r.conv.Queue(note):
				queued++
			default:
				pending = append(pending, note)
			}
			showQueue()
		case <-sent:
			queued = 0
			showQueue()
		case e := <-done:
			done, cancel, queued = nil, nil, 0
			left := append(e.unsent, pending...)
			pending = nil
			switch {
			case len(now) > 0:
				start(strings.Join(append(left, now...), "\n\n"))
				now = nil
			case cut:
				if len(left) > 0 {
					s.edit(func(l []rune) []rune { return giveBack(left, l) })
				}
			case len(left) > 0 && e.ok:
				start(strings.Join(left, "\n\n"))
			case len(left) > 0:
				s.edit(func(l []rune) []rune { return giveBack(left, l) })
			}
			cut = false
			showQueue()
		case err := <-readErr:
			if cancel != nil {
				cancel()
				<-done
			}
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
