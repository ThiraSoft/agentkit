package mcp

import (
	"context"
	"testing"

	"github.com/ThiraSoft/agentkit/llm"
)

func TestCallGivesImages(t *testing.T) {
	t.Setenv("TESTMCP_PIXEL", "1")
	m := NewManager([]ServerConfig{{Name: "t", Transport: "stdio", Command: testServerBinary(t)}})
	defer m.Close()
	if err := m.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	r, err := m.Call(context.Background(), "pixel", nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "a pixel" || len(r.Media) != 1 || r.Media[0].Type != llm.MediaImage || string(r.Media[0].Data) != "png" {
		t.Errorf("result %+v", r)
	}
}
