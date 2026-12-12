package agentkit

import (
	"context"
	"errors"
	"fmt"
)

// SubAgent is an agent that another one calls as a tool: Name and
// Description are what the calling model sees, Config builds the agent.
// A Config without Workdir takes its parent's, so that its built-in tools
// work in the same directory. See Agent.AsTool.
type SubAgent struct {
	Name        string
	Description string
	Config      Config
	// Hooks are those of the sub-agent's conversations; see AsTool.
	Hooks Hooks
}

type taskArgs struct {
	Task string `json:"task" jsonschema:"what to do, with all the context needed: the agent sees nothing else of the conversation"`
}

// AsTool makes the agent a tool another agent can call. Each call starts a
// new Conversation with system (the agent's System when empty), sends it
// the task and returns the answer; nothing is kept between calls. The
// calls are cut along with the turn that made them. h, the hooks of these
// conversations, runs in the goroutine of the tool call.
//
// When the task reaches MaxSteps, what the agent wrote so far is returned
// with a note saying it stopped, rather than an error that would lose it.
func (a *Agent) AsTool(name, description, system string, h Hooks) Tool {
	if system == "" {
		system = a.system
	}
	t, err := NewTool(name, description, func(ctx context.Context, args taskArgs) (string, error) {
		if args.Task == "" {
			return "", errors.New("no task")
		}
		turn, err := a.NewConversation(system).Send(ctx, args.Task, h)
		switch {
		case errors.Is(err, ErrMaxSteps):
			return turn.Text + fmt.Sprintf("\n[stopped after %d steps, the task may be unfinished]", turn.Steps), nil
		case err != nil:
			return "", err
		}
		return turn.Text, nil
	})
	if err != nil {
		// taskArgs always has a schema.
		panic(err)
	}
	return t
}
