package agentkit

import (
	"context"
	"errors"
	"strings"
	"sync"

	"github.com/ThiraSoft/agentkit/llm"
)

// ErrMaxSteps is returned when a turn reaches MaxSteps model calls
// without finishing.
var ErrMaxSteps = errors.New("agentkit: maximum number of steps reached")

// Hooks are called during a Send, within its goroutine. All are
// optional. A hook that blocks (OnFinish waiting for voice output,
// Approve waiting for user confirmation) does not see the cancellation
// triggered by another Send or by Reset: it is up to the caller to unblock
// whatever it is waiting on when canceling.
//
// Calling Send or Reset from within a hook of the active turn will deadlock;
// Messages and SetSystem remain permitted.
type Hooks struct {
	OnText func(chunk string)
	// OnReasoning receives what the model thinks before it answers, as it
	// streams, for the providers that stream it apart from the text
	// (OpenAI-compatible servers, Anthropic, Ollama). It is not in the
	// turn's text.
	OnReasoning  func(chunk string)
	OnToolCall   func(ToolCall)
	OnToolResult func(ToolResult)
	// OnStepEnd: the model finished a message requesting tool calls.
	OnStepEnd func()
	// OnFinish: the model finished its response, the turn is about to close.
	// It may block (e.g. voice finishing speech); if the turn is interrupted
	// during this time, it is treated as an interruption and OnInterrupt decides
	// what text is kept.
	OnFinish func()
	// Approve: returning false rejects the call; the model receives a rejection.
	Approve func(ToolCall) bool
	// Prepare receives a copy of the history before each model call
	// and returns what will be sent. The copy is shallow: mutating in place
	// nested slice contents (Media, ToolCalls) modifies history; replacing
	// a field or an entire slice has no effect.
	Prepare func(msgs []llm.Message) []llm.Message
	// OnInterrupt receives the text written by the model during an interrupted
	// turn and returns what should be kept in history.
	OnInterrupt func(written string) (kept string)
	// OnQueued receives a message given to Queue when it goes into the
	// history, on its way to the model.
	OnQueued func(text string)
	// OnMessage receives each answer of the model and each tool result, as
	// they come, once in the history: a caller that keeps the conversation
	// elsewhere follows it there. An answer cut on the way comes with what
	// was written; the "…" that stands for an empty one does not come, nor
	// what OnInterrupt changes.
	OnMessage func(llm.Message)
}

// Turn summarizes a Send.
type Turn struct {
	Text        string // assistant text of the turn, joined by double newlines
	Steps       int    // model calls
	Interrupted bool
	Usage       llm.Usage // summed over the model calls of the turn
	// Unsent are the messages given to Queue that never reached the
	// model, the turn having ended first (an error, MaxSteps, an
	// interruption), in the order they were queued.
	Unsent []string
}

// Conversation holds history, including the system prompt, and has only
// one active turn: a Send during another interrupts the first.
type Conversation struct {
	agent *Agent

	mu       sync.Mutex
	messages []llm.Message // messages[0] is always the system prompt
	running  *run
	queue    []string // Queue's messages, not yet in messages
}

type run struct {
	cancel context.CancelFunc
	done   chan struct{}
	// closing: the turn takes no more queued messages, it is ending.
	closing bool
}

// NewConversation starts a conversation, optionally with existing history
// (without system prompt).
func (a *Agent) NewConversation(system string, history ...llm.Message) *Conversation {
	msgs := append([]llm.Message{{Role: "system", Content: system}}, history...)
	return &Conversation{agent: a, messages: msgs}
}

// Messages returns a copy of the history.
func (c *Conversation) Messages() []llm.Message {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]llm.Message(nil), c.messages...)
}

// SetSystem replaces the system prompt without modifying the rest.
func (c *Conversation) SetSystem(system string) {
	c.mu.Lock()
	c.messages[0].Content = system
	c.mu.Unlock()
}

// Reset interrupts the active turn if any, then clears all messages
// except the system prompt.
//
// Calling Send or Reset from within a hook of the active turn will deadlock;
// Messages and SetSystem remain permitted.
func (c *Conversation) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.stopRunning()
	c.messages = c.messages[:1:1]
	c.queue = nil
}

// stopRunning cancels the active turn and waits until it finishes writing.
// Called with c.mu held, which is released during the wait.
func (c *Conversation) stopRunning() {
	for c.running != nil {
		prev := c.running
		c.mu.Unlock()
		prev.cancel()
		<-prev.done
		c.mu.Lock()
	}
}

// Queue gives text to the active turn without interrupting it: it reaches
// the model at the turn's next step, after the results of the tools under
// way (in the history, at the end of the last result, introduced as the
// user's), or, if the model is answering, once it
// has answered, the turn then going on with it, a user message that
// KeepTurns and KeepTokens count as the start of a turn. Messages queued
// together go in together, as one message.
//
// It returns false when no turn takes it: none is running, or the one
// running is ending; Send it then. Messages that a turn took but did not
// send are in its Turn.Unsent. Queue may be called from a hook.
func (c *Conversation) Queue(text string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.running == nil || c.running.closing {
		return false
	}
	c.queue = append(c.queue, text)
	return true
}

// queuedNote introduces, in a tool result, what the user queued while the
// tools ran.
const queuedNote = "\n\n[The user wrote while you worked:]\n"

// takeQueue moves the queued messages into the history, as one user
// message or, right after tool results, at the end of the last, and tells h. With last set and nothing queued, the turn takes
// no more: it reports whether there was anything.
func (c *Conversation) takeQueue(r *run, h Hooks, last bool) bool {
	c.mu.Lock()
	q := c.queue
	c.queue = nil
	if len(q) == 0 {
		if last {
			r.closing = true
		}
		c.mu.Unlock()
		return false
	}
	text := strings.Join(q, "\n\n")
	switch last := &c.messages[len(c.messages)-1]; last.Role {
	case "tool":
		// After tool results, a user message would break what several
		// providers require (an assistant message between the two, the
		// thinking blocks of the turn under way): it goes with the last
		// result instead, as the model reads it at the same point.
		last.Content += queuedNote + text
	case "user":
		// An answer without a word was not kept: one stands for it, so
		// that two user messages do not follow each other.
		c.messages = append(c.messages,
			llm.Message{Role: "assistant", Content: "…"},
			llm.Message{Role: "user", Content: text})
	default:
		c.messages = append(c.messages, llm.Message{Role: "user", Content: text})
	}
	c.mu.Unlock()
	if h.OnQueued != nil {
		h.OnQueued(text)
	}
	return true
}

// Send appends text to the history and runs the model and its tools
// until a response without tool calls is produced. Any active Send is
// interrupted first, and the new turn sees whatever remains of it.
//
// Calling Send or Reset from within a hook of the active turn will deadlock;
// Messages and SetSystem remain permitted.
func (c *Conversation) Send(ctx context.Context, text string, h Hooks) (Turn, error) {
	return c.SendMessage(ctx, llm.Message{Content: text}, h)
}

// SendMessage is Send for a message that carries more than text: images or
// sounds, in its Media. Its Role is the user's, whatever it says.
func (c *Conversation) SendMessage(ctx context.Context, m llm.Message, h Hooks) (Turn, error) {
	m.Role = "user"
	return c.turn(ctx, &m, h)
}

// Continue runs a turn on the history as it is, without a new message: one
// that already ends with the user's, or with tool results. Otherwise it is
// Send.
func (c *Conversation) Continue(ctx context.Context, h Hooks) (Turn, error) {
	return c.turn(ctx, nil, h)
}

func (c *Conversation) turn(ctx context.Context, m *llm.Message, h Hooks) (Turn, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	r := &run{cancel: cancel, done: make(chan struct{})}
	defer close(r.done)
	defer func() {
		c.mu.Lock()
		if c.running == r {
			c.running = nil
		}
		c.mu.Unlock()
	}()

	c.mu.Lock()
	c.stopRunning()
	c.running = r
	start := len(c.messages)
	if m != nil {
		c.messages = append(c.messages, *m)
	}
	c.mu.Unlock()

	turn, err := c.loop(ctx, h, start, r)
	c.mu.Lock()
	r.closing = true
	turn.Unsent, c.queue = c.queue, nil
	c.mu.Unlock()
	return turn, err
}

func (c *Conversation) loop(ctx context.Context, h Hooks, start int, r *run) (Turn, error) {
	a := c.agent
	var turn Turn
	for turn.Steps < a.maxSteps {
		turn.Steps++
		if turn.Steps > 1 {
			c.takeQueue(r, h, false)
		}
		req := c.Messages()
		if h.Prepare != nil {
			req = h.Prepare(req)
		}
		resp, err := a.provider.Stream(llm.WithReasoning(ctx, h.OnReasoning), req, a.defs, func(chunk string) error {
			if h.OnText != nil {
				h.OnText(chunk)
			}
			return nil
		})
		if resp != nil && resp.Usage != nil {
			turn.Usage = turn.Usage.Add(*resp.Usage)
		}
		if err != nil {
			// Calls from an incomplete response are unreliable: only text
			// is kept.
			if resp != nil && resp.Content != "" {
				c.add(llm.Message{Role: "assistant", Content: resp.Content}, h)
			}
			return c.end(ctx, h, start, turn, ctx.Err() != nil, err)
		}
		if resp == nil {
			resp = &llm.Message{}
		}
		resp.Role = "assistant"
		if resp.Content != "" || len(resp.ToolCalls) > 0 {
			c.add(*resp, h)
		}
		if len(resp.ToolCalls) == 0 {
			// Messages queued while the model answered make the turn go
			// on, with them.
			if ctx.Err() == nil && turn.Steps < a.maxSteps && c.takeQueue(r, h, true) {
				continue
			}
			if h.OnFinish != nil {
				h.OnFinish()
			}
			return c.end(ctx, h, start, turn, ctx.Err() != nil, nil)
		}
		if h.OnStepEnd != nil {
			h.OnStepEnd()
		}
		// Each call receives a result, even if interrupted: pairs remain
		// complete by construction.
		a.runTools(ctx, resp.ToolCalls, h, func(r ToolResult) { c.add(toolMessage(r), h) })
		if ctx.Err() != nil {
			return c.end(ctx, h, start, turn, true, ctx.Err())
		}
	}
	return c.end(ctx, h, start, turn, ctx.Err() != nil, ErrMaxSteps)
}

func (c *Conversation) add(m llm.Message, h Hooks) {
	c.mu.Lock()
	c.messages = append(c.messages, m)
	c.mu.Unlock()
	if h.OnMessage != nil {
		h.OnMessage(m)
	}
}

// end closes the turn. If interrupted, its assistant text is replaced by
// whatever OnInterrupt keeps, or "…" if nothing is kept. If not interrupted
// and the last message in history is not an assistant message (early error,
// empty response, or turn ending on tool results), an assistant message "…"
// is added to maintain the user/assistant alternation in history, without
// modifying turn.Text.
func (c *Conversation) end(ctx context.Context, h Hooks, start int, turn Turn, cut bool, err error) (Turn, error) {
	if cut {
		turn.Interrupted = true
		err = ctx.Err()
		// What was cut starts at the last user message: the answers
		// before a queued message are complete, and stay as they are.
		c.mu.Lock()
		cutFrom := start
		for i := len(c.messages) - 1; i > start; i-- {
			if c.messages[i].Role == "user" {
				cutFrom = i
				break
			}
		}
		written := assistantText(c.messages[cutFrom:])
		c.mu.Unlock()
		kept := written
		if h.OnInterrupt != nil {
			kept = h.OnInterrupt(written)
		}
		if strings.TrimSpace(kept) == "" {
			kept = "…"
		}
		c.mu.Lock()
		c.keep(cutFrom, kept)
		c.mu.Unlock()
	}
	c.mu.Lock()
	turn.Text = assistantText(c.messages[start:])
	if !cut && len(c.messages) > 0 && c.messages[len(c.messages)-1].Role != "assistant" {
		c.messages = append(c.messages, llm.Message{Role: "assistant", Content: "…"})
	}
	c.mu.Unlock()
	return turn, err
}

// keep replaces the turn's assistant text with kept: it goes into the last
// message if it is an assistant without tool calls, or into a new message
// at the end of the turn. Called with c.mu held.
func (c *Conversation) keep(start int, kept string) {
	for i := start; i < len(c.messages); i++ {
		if c.messages[i].Role == "assistant" {
			c.messages[i].Content = ""
		}
	}
	// A turn Continue started, cut before it wrote anything, has no message
	// of its own: the last one is not its to change.
	if len(c.messages) > start {
		last := &c.messages[len(c.messages)-1]
		if last.Role == "assistant" && len(last.ToolCalls) == 0 {
			last.Content = kept
			return
		}
	}
	c.messages = append(c.messages, llm.Message{Role: "assistant", Content: kept})
}

// assistantText joins the text of the assistant messages of msgs. A "…"
// that stands for an answer without a word counts only when there is
// nothing else.
func assistantText(msgs []llm.Message) string {
	var parts []string
	placeholder := false
	for _, m := range msgs {
		switch {
		case m.Role != "assistant" || m.Content == "":
		case m.Content == "…":
			placeholder = true
		default:
			parts = append(parts, m.Content)
		}
	}
	if len(parts) == 0 && placeholder {
		return "…"
	}
	return strings.Join(parts, "\n\n")
}
