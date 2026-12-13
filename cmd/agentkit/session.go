package main

// A session file keeps a conversation, one JSON line per message appended as
// the conversation goes, so a task can be taken up where it stopped and a
// terminal can show it while it runs. The lines follow the shape of Claude
// Code's transcripts (type, uuid, message.content as blocks) for what a
// reader of those shows, and carry the whole llm.Message under "agentkit"
// for the history to be rebuilt. A "truncate" line cuts the history back to
// its first length messages: what came after was rewritten (a cut turn) or
// cleared.
//
// Each process also writes <home>/sessions/<pid>.json while it runs, naming
// its session and transcript, as Claude Code does: a terminal finds the
// conversation of the program in a pane by its pid.

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/agentkit/llm"
)

// line is one line of a session file.
type line struct {
	Type      string       `json:"type"` // system, user, assistant, truncate, queue-operation, attachment
	UUID      string       `json:"uuid,omitempty"`
	SessionID string       `json:"sessionId,omitempty"`
	Timestamp string       `json:"timestamp"`
	Cwd       string       `json:"cwd,omitempty"`
	IsMeta    bool         `json:"isMeta,omitempty"`
	Message   *lineMessage `json:"message,omitempty"`
	Length    *int         `json:"length,omitempty"` // of a truncate line
	Agentkit  *llm.Message `json:"agentkit,omitempty"`
	// Operation and Content are those of a queue-operation line: enqueue,
	// dequeue or remove, and the message.
	Operation  string          `json:"operation,omitempty"`
	Content    string          `json:"content,omitempty"`
	Attachment *lineAttachment `json:"attachment,omitempty"`
}

// lineAttachment is a queued message that reached the model, as Claude Code
// records it: a queued_command whose origin is human.
type lineAttachment struct {
	Type   string     `json:"type"`
	Prompt string     `json:"prompt"`
	Origin lineOrigin `json:"origin"`
}

type lineOrigin struct {
	Kind string `json:"kind"`
}

// lineMessage is the message as Claude Code writes it: a string for what the
// user typed, else blocks.
type lineMessage struct {
	Role    string     `json:"role"`
	Content any        `json:"content"`
	Usage   *lineUsage `json:"usage,omitempty"`
}

type lineUsage struct {
	InputTokens      int `json:"input_tokens"`
	OutputTokens     int `json:"output_tokens"`
	CacheReadTokens  int `json:"cache_read_input_tokens"`
	CacheWriteTokens int `json:"cache_creation_input_tokens"`
}

type block struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   string          `json:"content,omitempty"`
}

// session is the file a conversation is kept in. written mirrors what the
// file holds, so that each save appends only what changed. The queue of the
// turn under way is written as Claude Code writes its own, for a terminal
// to show what waits: an enqueue line when a message is queued, a dequeue
// and an attachment line when it reaches the model, a remove line when the
// turn ends without it.
type session struct {
	mu      sync.Mutex // the turn saves while the terminal queues
	home    string     // the agentkit directory (~/.agentkit)
	path    string
	id      string
	cwd     string
	auto    bool // a file agentkit named, under home; not one given with -session
	written []llm.Message
	cutAt   int64 // where a last line cut short begins, dropped on the next save; -1 if none
	// delivered is the text of the user message the queue has just put in
	// the history, if it did: its line is meta, the attachments having
	// shown each message.
	delivered string
}

// agentkitHome is $AGENTKIT_HOME, else ~/.agentkit.
func agentkitHome() (string, error) {
	if h := os.Getenv("AGENTKIT_HOME"); h != "" {
		return h, nil
	}
	h, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(h, ".agentkit"), nil
}

// projectDir is the directory of cwd's sessions: cwd with every character
// that is not a letter or a digit turned into a dash, as Claude Code names it.
func projectDir(home, cwd string) string {
	b := []byte(cwd)
	for i, c := range b {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			b[i] = '-'
		}
	}
	return filepath.Join(home, "projects", string(b))
}

// openSession finds the session the flags name and reads its history: the
// file of -session, the last session of cwd with -continue, the session of
// id with -resume, else a new one under home. The history is nil for a
// session not begun.
func openSession(home, cwd, path string, cont bool, resume string) (*session, []llm.Message, error) {
	s := &session{home: home, cwd: cwd, path: path, cutAt: -1}
	switch {
	case path != "":
	case resume != "":
		matches, _ := filepath.Glob(filepath.Join(home, "projects", "*", resume+".jsonl"))
		if len(matches) == 0 {
			return nil, nil, fmt.Errorf("no session %s in %s", resume, home)
		}
		s.path, s.auto = matches[0], true
	case cont:
		last, err := lastSession(projectDir(home, cwd))
		if err != nil {
			return nil, nil, err
		}
		s.path, s.auto = last, true
	default:
		s.newFile()
		return s, nil, nil
	}
	history, id, err := s.load()
	if err != nil {
		return nil, nil, err
	}
	s.id = id
	if s.id == "" {
		s.id = newUUID()
	}
	return s, history, nil
}

// lastSession is the session file of dir written last.
func lastSession(dir string) (string, error) {
	matches, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	if len(matches) == 0 {
		return "", fmt.Errorf("no session to continue in %s", dir)
	}
	times := make(map[string]time.Time, len(matches))
	for _, m := range matches {
		if st, err := os.Stat(m); err == nil {
			times[m] = st.ModTime()
		}
	}
	sort.Slice(matches, func(i, j int) bool { return times[matches[i]].After(times[matches[j]]) })
	return matches[0], nil
}

// newFile starts a new session under home, written on the first save.
func (s *session) newFile() {
	s.id = newUUID()
	s.path = filepath.Join(projectDir(s.home, s.cwd), s.id+".jsonl")
	s.auto = true
	s.written, s.cutAt = nil, -1
}

// load reads the history the file holds, and the session id its lines
// carry. A file that does not exist is a session not begun. A last line cut
// short, by a run that died while it wrote, is not part of the history.
func (s *session) load() ([]llm.Message, string, error) {
	raw, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, "", nil
	}
	if err != nil {
		return nil, "", err
	}
	if t := bytes.TrimSpace(raw); len(t) > 0 && t[0] == '[' {
		return nil, "", fmt.Errorf("session %s is in agentkit's former format (one JSON array): start a new session", s.path)
	}
	// A last line cut short, by a run that died while it wrote, is not part
	// of the history; the next save drops it.
	if i := bytes.LastIndexByte(raw, '\n'); i < len(raw)-1 {
		raw, s.cutAt = raw[:i+1], int64(i+1)
	}
	var msgs []llm.Message
	var id string
	for n, text := range bytes.Split(raw, []byte("\n")) {
		text = bytes.TrimSpace(text)
		if len(text) == 0 {
			continue
		}
		var l line
		if err := json.Unmarshal(text, &l); err != nil {
			return nil, "", fmt.Errorf("session %s, line %d: %w", s.path, n+1, err)
		}
		if id == "" {
			id = l.SessionID
		}
		switch {
		case l.Type == "truncate" && l.Length != nil:
			if *l.Length < 0 || *l.Length > len(msgs) {
				return nil, "", fmt.Errorf("session %s, line %d: truncate to %d of %d messages", s.path, n+1, *l.Length, len(msgs))
			}
			msgs = msgs[:*l.Length]
		case l.Agentkit != nil:
			m := *l.Agentkit
			if l.Message != nil && l.Message.Usage != nil {
				u := l.Message.Usage
				m.Usage = &llm.Usage{InputTokens: u.InputTokens, OutputTokens: u.OutputTokens,
					CacheReadTokens: u.CacheReadTokens, CacheWriteTokens: u.CacheWriteTokens}
			}
			msgs = append(msgs, m)
		}
	}
	if len(msgs) > 0 && msgs[0].Role != "system" {
		return nil, "", fmt.Errorf("session %s: the history does not open with a system prompt", s.path)
	}
	s.written = append([]llm.Message(nil), msgs...)
	return msgs, id, nil
}

// save appends to the file what msgs holds beyond what it has: the new
// messages, after a truncate line if an earlier one changed or went away.
func (s *session) save(msgs []llm.Message) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	same := 0
	for same < len(msgs) && same < len(s.written) && sameMessage(msgs[same], s.written[same]) {
		same++
	}
	var buf bytes.Buffer
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if same < len(s.written) {
		n := same
		if err := writeLine(&buf, line{Type: "truncate", SessionID: s.id, Timestamp: now, Length: &n}); err != nil {
			return err
		}
	}
	for _, m := range msgs[same:] {
		l := s.line(m, now)
		if m.Role == "user" && s.delivered != "" && m.Content == s.delivered {
			l.IsMeta = true
		}
		if err := writeLine(&buf, l); err != nil {
			return err
		}
	}
	s.delivered = ""
	if err := s.append(buf.Bytes()); err != nil {
		return err
	}
	s.written = append([]llm.Message(nil), msgs...)
	return nil
}

// append adds raw to the end of the file, the last line cut short dropped
// first.
func (s *session) append(raw []byte) error {
	if len(raw) == 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o700); err != nil {
		return err
	}
	if s.cutAt >= 0 {
		if err := os.Truncate(s.path, s.cutAt); err != nil {
			return err
		}
		s.cutAt = -1
	}
	f, err := os.OpenFile(s.path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(raw); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// queueOp writes that text was queued (enqueue) or left the queue without
// reaching the model (remove).
func (s *session) queueOp(op, text string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var buf bytes.Buffer
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if err := writeLine(&buf, line{Type: "queue-operation", Operation: op, Content: text, SessionID: s.id, Timestamp: now}); err != nil {
		return err
	}
	return s.append(buf.Bytes())
}

// deliver writes that the queued texts reached the model, put in the
// history as joined: each leaves the queue and shows as an attachment, and
// the user message joined is, if it is one, meta.
func (s *session) deliver(texts []string, joined string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var buf bytes.Buffer
	now := time.Now().UTC().Format(time.RFC3339Nano)
	for _, t := range texts {
		if err := writeLine(&buf, line{Type: "queue-operation", Operation: "dequeue", SessionID: s.id, Timestamp: now}); err != nil {
			return err
		}
		att := &lineAttachment{Type: "queued_command", Prompt: t, Origin: lineOrigin{Kind: "human"}}
		if err := writeLine(&buf, line{Type: "attachment", UUID: newUUID(), SessionID: s.id, Timestamp: now, Cwd: s.cwd, Attachment: att}); err != nil {
			return err
		}
	}
	s.delivered = joined
	return s.append(buf.Bytes())
}

// sameMessage compares two messages as they are kept: Usage is not.
func sameMessage(a, b llm.Message) bool {
	ja, err1 := json.Marshal(a)
	jb, err2 := json.Marshal(b)
	return err1 == nil && err2 == nil && bytes.Equal(ja, jb)
}

func writeLine(buf *bytes.Buffer, l line) error {
	raw, err := json.Marshal(l)
	if err != nil {
		return err
	}
	buf.Write(raw)
	buf.WriteByte('\n')
	return nil
}

// line is the line that keeps m. A tool result is a user line, as in
// Claude's transcripts; the model's reasoning stays in the agentkit field
// only, so that a reader showing Claude's thinking blocks does not show it.
func (s *session) line(m llm.Message, now string) line {
	keep := m
	l := line{UUID: newUUID(), SessionID: s.id, Timestamp: now, Cwd: s.cwd, Agentkit: &keep}
	switch m.Role {
	case "system":
		l.Type = "system"
	case "user":
		l.Type = "user"
		l.Message = &lineMessage{Role: "user", Content: m.Content}
	case "tool":
		l.Type = "user"
		l.Message = &lineMessage{Role: "user", Content: []block{{Type: "tool_result", ToolUseID: m.ToolID, Content: m.Content}}}
	default:
		l.Type = "assistant"
		blocks := []block{}
		if m.Content != "" {
			blocks = append(blocks, block{Type: "text", Text: m.Content})
		}
		for _, c := range m.ToolCalls {
			input := c.Function.Arguments
			if !json.Valid(input) {
				input = json.RawMessage("{}")
			}
			blocks = append(blocks, block{Type: "tool_use", ID: c.ID, Name: c.Function.Name, Input: input})
		}
		l.Message = &lineMessage{Role: "assistant", Content: blocks}
		if u := m.Usage; u != nil {
			l.Message.Usage = &lineUsage{InputTokens: u.InputTokens, OutputTokens: u.OutputTokens,
				CacheReadTokens: u.CacheReadTokens, CacheWriteTokens: u.CacheWriteTokens}
		}
	}
	return l
}

// reset follows a cleared history: a session agentkit named gives way to a
// new one, as Claude Code does on /clear; a file given with -session keeps
// going, and the next save truncates it.
func (s *session) reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.auto {
		s.newFile()
	}
}

// pidFile is the file that names the session of process pid while it runs.
func (s *session) pidFile(pid int) string {
	return filepath.Join(s.home, "sessions", fmt.Sprintf("%d.json", pid))
}

// announce writes the pid file of the running process, naming the session
// and its transcript.
func (s *session) announce(pid int) error {
	path, err := filepath.Abs(s.path)
	if err != nil {
		return err
	}
	raw, err := json.Marshal(map[string]any{
		"pid": pid, "sessionId": s.id, "cwd": s.cwd, "transcript": path,
		"startedAt": time.Now().UnixMilli(),
	})
	if err != nil {
		return err
	}
	p := s.pidFile(pid)
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func newUUID() string {
	var b [16]byte
	rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	h := fmt.Sprintf("%x", b)
	return strings.Join([]string{h[:8], h[8:12], h[12:16], h[16:20], h[20:]}, "-")
}
