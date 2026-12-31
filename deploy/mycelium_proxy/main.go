// Command mycelium-proxy bridges a local stdio MCP session to an internal SSE
// MCP server. It uses only the Go standard library so release binaries are
// self-contained on macOS and Windows. Claude launches the binary from the
// Mycelium plugin; JSON-RPC messages arrive on stdin and leave on stdout.
package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

const (
	maxMessageBytes = 64 * 1024 * 1024
	startupTimeout  = 20 * time.Second
)

type proxy struct {
	client        *http.Client
	serverURL     *url.URL
	stdin         io.Reader
	stdout        io.Writer
	endpointReady chan string
}

func main() {
	serverURL := flag.String("url", "", "internal SSE MCP URL")
	flag.Parse()

	if *serverURL == "" {
		fmt.Fprintln(os.Stderr, "mycelium-proxy: --url is required")
		os.Exit(2)
	}

	parsedURL, err := url.Parse(*serverURL)
	if err != nil || parsedURL.Scheme == "" || parsedURL.Host == "" {
		fmt.Fprintf(os.Stderr, "mycelium-proxy: invalid --url %q\n", *serverURL)
		os.Exit(2)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	bridge := newProxy(parsedURL, os.Stdin, os.Stdout)
	if err := bridge.run(ctx); err != nil && !errors.Is(err, context.Canceled) {
		fmt.Fprintf(os.Stderr, "mycelium-proxy: %v\n", err)
		os.Exit(1)
	}
}

func newProxy(serverURL *url.URL, stdin io.Reader, stdout io.Writer) *proxy {
	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 10 * time.Second}).DialContext,
		ResponseHeaderTimeout: 20 * time.Second,
		IdleConnTimeout:       90 * time.Second,
	}

	return &proxy{
		client:        &http.Client{Transport: transport},
		serverURL:     serverURL,
		stdin:         stdin,
		stdout:        stdout,
		endpointReady: make(chan string, 1),
	}
}

func (p *proxy) run(ctx context.Context) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	sseErrors := make(chan error, 1)
	go func() {
		sseErrors <- p.readSSE(ctx)
	}()

	endpoint, err := p.waitForEndpoint(ctx, sseErrors)
	if err != nil {
		return err
	}

	messages, inputErrors := scanInput(p.stdin)
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-sseErrors:
			return fmt.Errorf("SSE connection closed: %w", err)
		case err := <-inputErrors:
			return err
		case message, ok := <-messages:
			if !ok {
				return nil
			}
			if err := p.postMessage(ctx, endpoint, message); err != nil {
				return err
			}
		}
	}
}

func (p *proxy) waitForEndpoint(ctx context.Context, sseErrors <-chan error) (string, error) {
	timer := time.NewTimer(startupTimeout)
	defer timer.Stop()

	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case err := <-sseErrors:
		return "", fmt.Errorf("SSE startup failed: %w", err)
	case <-timer.C:
		return "", fmt.Errorf("SSE server did not publish a message endpoint within %s", startupTimeout)
	case endpoint := <-p.endpointReady:
		return endpoint, nil
	}
}

func (p *proxy) readSSE(ctx context.Context) error {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, p.serverURL.String(), nil)
	if err != nil {
		return err
	}
	request.Header.Set("Accept", "text/event-stream")
	request.Header.Set("Cache-Control", "no-cache")
	request.Header.Set("User-Agent", "mycelium-proxy/0.1.3")

	response, err := p.client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()

	if response.StatusCode < 200 || response.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(response.Body, 4096))
		return fmt.Errorf("GET %s returned %s: %s", p.serverURL, response.Status, strings.TrimSpace(string(body)))
	}

	return p.consumeSSE(response.Body, response.Request.URL)
}

func (p *proxy) consumeSSE(reader io.Reader, responseURL *url.URL) error {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64*1024), maxMessageBytes)

	eventName := "message"
	dataLines := make([]string, 0, 1)
	endpointPublished := false

	for scanner.Scan() {
		line := strings.TrimSuffix(scanner.Text(), "\r")
		if line == "" {
			if err := p.dispatchEvent(eventName, dataLines, responseURL, &endpointPublished); err != nil {
				return err
			}
			eventName = "message"
			dataLines = dataLines[:0]
			continue
		}

		if strings.HasPrefix(line, ":") {
			continue
		}

		field, value := splitSSEField(line)
		switch field {
		case "event":
			eventName = value
		case "data":
			dataLines = append(dataLines, value)
		}
	}

	if err := scanner.Err(); err != nil {
		return err
	}
	return io.ErrUnexpectedEOF
}

func splitSSEField(line string) (string, string) {
	field, value, found := strings.Cut(line, ":")
	if !found {
		return line, ""
	}
	return field, strings.TrimPrefix(value, " ")
}

func (p *proxy) dispatchEvent(
	eventName string,
	dataLines []string,
	responseURL *url.URL,
	endpointPublished *bool,
) error {
	if len(dataLines) == 0 {
		return nil
	}

	data := strings.Join(dataLines, "\n")
	switch eventName {
	case "endpoint":
		if *endpointPublished {
			return nil
		}
		endpoint, err := resolveEndpoint(responseURL, data)
		if err != nil {
			return err
		}
		p.endpointReady <- endpoint
		*endpointPublished = true
	case "message":
		if _, err := io.WriteString(p.stdout, data+"\n"); err != nil {
			return fmt.Errorf("write MCP response: %w", err)
		}
	}
	return nil
}

func resolveEndpoint(responseURL *url.URL, endpoint string) (string, error) {
	parsedEndpoint, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil {
		return "", fmt.Errorf("invalid SSE message endpoint %q: %w", endpoint, err)
	}
	if parsedEndpoint.String() == "" {
		return "", errors.New("SSE server published an empty message endpoint")
	}
	return responseURL.ResolveReference(parsedEndpoint).String(), nil
}

func scanInput(reader io.Reader) (<-chan []byte, <-chan error) {
	messages := make(chan []byte)
	errorsFound := make(chan error, 1)

	go func() {
		defer close(messages)
		scanner := bufio.NewScanner(reader)
		scanner.Buffer(make([]byte, 64*1024), maxMessageBytes)

		for scanner.Scan() {
			message := bytes.TrimSpace(scanner.Bytes())
			if len(message) == 0 {
				continue
			}
			copyOfMessage := append([]byte(nil), message...)
			messages <- copyOfMessage
		}

		if err := scanner.Err(); err != nil {
			errorsFound <- fmt.Errorf("read MCP request: %w", err)
		}
		close(errorsFound)
	}()

	return messages, errorsFound
}

func (p *proxy) postMessage(ctx context.Context, endpoint string, message []byte) error {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(message))
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json, text/event-stream")
	request.Header.Set("User-Agent", "mycelium-proxy/0.1.3")

	response, err := p.client.Do(request)
	if err != nil {
		return fmt.Errorf("POST MCP message: %w", err)
	}
	defer response.Body.Close()

	body, readErr := io.ReadAll(io.LimitReader(response.Body, 4096))
	if readErr != nil {
		return fmt.Errorf("read MCP POST response: %w", readErr)
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return fmt.Errorf("POST %s returned %s: %s", endpoint, response.Status, strings.TrimSpace(string(body)))
	}
	return nil
}
