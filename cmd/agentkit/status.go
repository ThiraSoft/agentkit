package main

// agentkit tells the terminal it runs in what it is doing, through the
// Program Status Protocol (OSC 7501) that Claude Code speaks too: idle at
// the prompt, working during a turn (the tool it runs, the size of the
// conversation), done or error when the turn ends. A terminal that knows
// the protocol shows it on the pane; any other ignores it.

import (
	"encoding/base64"
	"fmt"
	"strings"

	"github.com/ThiraSoft/agentkit/llm"
)

// statusID names agentkit's record in the terminal.
const statusID = "agentkit"

// report sends one state, with its kind (blocked only) and message, if
// there is a terminal to tell.
func (r *repl) report(state, kind, msg string) {
	if r.status == nil {
		return
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\x1b]7501;id=%s:state=%s:app=%s", statusID, state, statusID)
	if kind != "" {
		fmt.Fprintf(&b, ":kind=%s", kind)
	}
	if state == "working" && r.tokens != "" {
		if msg == "" {
			msg = r.tokens
		} else if msg != r.tokens {
			msg += " · " + r.tokens
		}
	}
	if msg = statusText(msg); msg != "" {
		fmt.Fprintf(&b, ":msg=%s", base64.StdEncoding.EncodeToString([]byte(msg)))
	}
	b.WriteString("\x1b\\")
	fmt.Fprint(r.status, b.String())
}

// clearStatus takes agentkit's record off the terminal, when it leaves.
func (r *repl) clearStatus() {
	if r.status != nil {
		fmt.Fprintf(r.status, "\x1b]7501;id=%s:state=clear\x1b\\", statusID)
	}
}

// statusText is msg on one line without control characters, cut to fit
// the protocol's 2048 bytes.
func statusText(msg string) string {
	msg = strings.Map(func(c rune) rune {
		if c < 0x20 || c == 0x7f || (c >= 0x80 && c < 0xa0) {
			return ' '
		}
		return c
	}, msg)
	msg = strings.TrimSpace(msg)
	for len(msg) > 2000 {
		_, size := lastRune(msg)
		msg = msg[:len(msg)-size]
	}
	return msg
}

func lastRune(s string) (rune, int) {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i]&0xc0 != 0x80 {
			return rune(s[i]), len(s) - i
		}
	}
	return 0, len(s)
}

// tokensMsg is the size of the conversation as the last answer counted it
// ("23k tokens"), "" before any answer reported it.
func tokensMsg(msgs []llm.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if u := msgs[i].Usage; u != nil {
			n := u.InputTokens + u.CacheReadTokens + u.CacheWriteTokens + u.OutputTokens
			if n < 1000 {
				return fmt.Sprintf("%d tokens", n)
			}
			return fmt.Sprintf("%dk tokens", (n+500)/1000)
		}
	}
	return ""
}
