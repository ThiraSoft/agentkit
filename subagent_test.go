package agentkit

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ThiraSoft/agentkit/llm"
)

func TestAsToolRunsATaskInANewConversation(t *testing.T) {
	sub := &fakeProvider{replies: []fakeReply{{chunks: []string{"done: 4"}}, {chunks: []string{"done: 6"}}}}
	main := &fakeProvider{replies: []fakeReply{
		{calls: []llm.ToolCall{call("1", "helper", `{"task":"2+2"}`)}},
		{chunks: []string{"It is 4."}},
		{calls: []llm.ToolCall{call("2", "helper", `{"task":"3+3"}`)}},
		{chunks: []string{"It is 6."}},
	}}
	a := newTestAgent(t, main, Config{SubAgents: []SubAgent{{
		Name: "helper", Description: "does sums",
		Config: Config{ProviderImpl: sub, System: "You add."},
	}}})
	conv := a.NewConversation("system")
	for _, q := range []string{"2+2?", "3+3?"} {
		if _, err := conv.Send(context.Background(), q, Hooks{}); err != nil {
			t.Fatal(err)
		}
	}
	if got := main.request(1)[3].Content; got != "done: 4" {
		t.Errorf("tool result %q, want the sub-agent's answer", got)
	}
	// Each call is a conversation of its own, with the sub-agent's system.
	second := sub.request(1)
	if roles(second) != "system,user" || second[0].Content != "You add." || second[1].Content != "3+3" {
		t.Errorf("second sub-agent request %+v", second)
	}
}

func TestAsToolKeepsWhatItWroteAtMaxSteps(t *testing.T) {
	sub := &fakeProvider{replies: []fakeReply{
		{chunks: []string{"half"}, calls: []llm.ToolCall{call("1", "missing", `{}`)}},
	}}
	a := newTestAgent(t, sub, Config{MaxSteps: 1})
	out, err := a.AsTool("helper", "", "", Hooks{}).Run(context.Background(), []byte(`{"task":"go"}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "half") || !strings.Contains(out, "stopped after 1 steps") {
		t.Errorf("got %q", out)
	}
}

func TestAsToolWithoutTask(t *testing.T) {
	a := newTestAgent(t, &fakeProvider{}, Config{})
	if _, err := a.AsTool("helper", "", "", Hooks{}).Run(context.Background(), []byte(`{}`)); err == nil {
		t.Error("no error for an empty task")
	}
}

func TestSubAgentErrorsAreNamed(t *testing.T) {
	_, err := New(context.Background(), Config{ProviderImpl: &fakeProvider{}, SubAgents: []SubAgent{{
		Name: "helper", Config: Config{Provider: "nope"},
	}}})
	if err == nil || !strings.Contains(err.Error(), `sub-agent "helper"`) {
		t.Errorf("got %v", err)
	}
	_, err = New(context.Background(), Config{ProviderImpl: &fakeProvider{}, SubAgents: []SubAgent{{
		Config: Config{ProviderImpl: &fakeProvider{}},
	}}})
	if err == nil {
		t.Error("a sub-agent without a name was accepted")
	}
}

func TestSubAgentTakesItsParentsWorkdir(t *testing.T) {
	dir := t.TempDir()
	a := newTestAgent(t, &fakeProvider{}, Config{Workdir: dir, SubAgents: []SubAgent{{
		Name: "coder", Config: Config{ProviderImpl: &fakeProvider{}, Builtins: []string{"list_dir"}},
	}}})
	if got := a.subs[0].local["list_dir"]; got.Run == nil {
		t.Fatal("the sub-agent has no list_dir")
	}
	os.WriteFile(filepath.Join(dir, "marker.txt"), nil, 0o600)
	out, err := a.subs[0].local["list_dir"].Run(context.Background(), []byte(`{}`))
	if err != nil || !strings.Contains(out, "marker.txt") {
		t.Errorf("list_dir gave %q, %v", out, err)
	}
}
