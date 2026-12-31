package main

import (
	"bytes"
	"errors"
	"io"
	"net/url"
	"strings"
	"testing"
	"time"
)

// TestConsumeSSEPublishesEndpointAndMessages verifies that the proxy resolves a
// relative POST endpoint and forwards each SSE JSON-RPC message as one stdio line,
// in arrival order. A repeated endpoint event neither replaces the first endpoint nor
// stalls the messages after it, an event without a name counts as a message, and an
// event of another kind is not forwarded.
func TestConsumeSSEPublishesEndpointAndMessages(t *testing.T) {
	serverURL, err := url.Parse("http://internal.example/sse")
	if err != nil {
		t.Fatal(err)
	}

	var stdout bytes.Buffer
	bridge := &proxy{
		stdout:        &stdout,
		endpointReady: make(chan string, 1),
	}
	events := strings.Join([]string{
		"event: endpoint",
		"data: /messages/?session_id=test-session",
		"",
		"event: message",
		`data: {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}`,
		"",
		"event: endpoint",
		"data: /messages/?session_id=repeated-session",
		"",
		`data: {"jsonrpc":"2.0","id":3,"result":{}}`,
		"",
		"event: ping",
		"data: 2026-12-01T00:00:00Z",
		"",
		"event: message",
		`data: {"jsonrpc":"2.0","id":2,"result":{}}`,
		"",
		"",
	}, "\n")

	finished := make(chan error, 1)
	go func() { finished <- bridge.consumeSSE(strings.NewReader(events), serverURL) }()
	select {
	case err = <-finished:
	case <-time.After(10 * time.Second):
		t.Fatal("the stream stalled before its last message")
	}
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("expected the finite test stream to end with io.ErrUnexpectedEOF, got %v", err)
	}

	endpoint := <-bridge.endpointReady
	if endpoint != "http://internal.example/messages/?session_id=test-session" {
		t.Fatalf("unexpected resolved endpoint: %s", endpoint)
	}

	expectedOutput := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}`,
		`{"jsonrpc":"2.0","id":3,"result":{}}`,
		`{"jsonrpc":"2.0","id":2,"result":{}}`,
		"",
	}, "\n")
	if stdout.String() != expectedOutput {
		t.Fatalf("unexpected stdout:\n%s", stdout.String())
	}
}

// TestSplitSSEField preserves colons inside values so absolute URLs and JSON
// payloads are not corrupted while the protocol field prefix is removed. As the
// event-stream format defines, only one space after the first colon is dropped,
// and a line without a colon is a field name with an empty value.
func TestSplitSSEField(t *testing.T) {
	cases := []struct{ line, field, value string }{
		{"data: http://internal.example/messages", "data", "http://internal.example/messages"},
		{"data:http://internal.example/messages", "data", "http://internal.example/messages"},
		{"data:  indented ", "data", " indented "},
		{"data:\ttabbed", "data", "\ttabbed"},
		{"event:", "event", ""},
		{"data", "data", ""},
	}
	for _, expected := range cases {
		field, value := splitSSEField(expected.line)
		if field != expected.field || value != expected.value {
			t.Errorf("unexpected split of %q: field=%q value=%q", expected.line, field, value)
		}
	}
}
