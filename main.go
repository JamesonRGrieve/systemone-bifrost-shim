// SPDX-License-Identifier: AGPL-3.0-or-later

// systemone-bifrost-shim exposes an OpenAI-compatible chat surface (/v1/models,
// /v1/chat/completions) in front of llama-server's native decision endpoint
// (/v1/systemone), so decision models such as LiquidAI d1 can be registered as a
// custom OpenAI provider in the bifrost gateway.
//
// A decision model does not generate text: it reads a state and typed questions
// (noul, choice, score) and returns calibrated answers in one forward pass. The
// shim carries that request inside an ordinary chat completion:
//
//   - the last user message is a JSON object {"state": ..., "questions": {...}}
//     (plus any other /v1/systemone field, e.g. "images");
//   - or the request body carries it as a top-level "systemone" object.
//
// If the object has no "state", the text of the system and earlier messages is
// used as the state. The answer comes back as the assistant message content: the
// upstream JSON, unchanged, so a client asking for response_format json_object
// can json.loads it directly.
//
// Each entry in models.json is one OpenAI "model" bound to one or more
// llama-servers serving that same model ("upstream", or "upstreams" for several,
// e.g. one per GPU). Each request goes to the upstream with the fewest requests in
// flight, ties broken at random. "tiers" orders upstreams fastest first and fills
// them top down: a tier takes requests while one of its upstreams holds fewer than
// its fill_below, and only the overflow reaches the tier under it
// ("prefer_first_below": N is the two-tier shorthand). A model of kind "embeddings" is a
// llama-server --embedding behind POST /v1/embeddings, passed through as is, so a
// GPU tier's embedder rides the same bifrost provider. Config is read at startup.
//
// Each call is tied to its caller: when the caller hangs up, the upstream request is
// cancelled, and llama-server drops the task. An upstream already holding
// max_in_flight requests (per model, default 16: its slots plus a short queue) is
// not sent more; the shim answers 503 with Retry-After at once, so a flood is
// turned away instead of queuing for minutes and timing out (RPG, 2026-12-07:
// 4,344 questions sent at once held both 970s in timeouts for three hours).
//
// stdlib only -> a single static binary. Env:
//
//	SHIM_ADDR    listen address           (default 0.0.0.0:8190)
//	SHIM_CONFIG  path to models.json       (default ./config/models.json)
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync/atomic"
	"time"
)

const httpTimeout = 120 * time.Second // a cold model load plus a long state

const defaultMaxInFlight = 16 // per upstream: llama-server's 4 slots plus a short queue

type modelCfg struct {
	Upstream string `json:"upstream"` // llama-server base URL, e.g. http://127.0.0.1:8080
	// Upstreams lists several llama-servers serving the same model (one per GPU);
	// "upstream", if set too, is added first.
	Upstreams []string `json:"upstreams"`
	// Kind is "decision" (default: chat completions -> /v1/systemone) or
	// "embeddings" (/v1/embeddings passed through to a llama-server --embedding).
	Kind string `json:"kind"`
	// MaxInFlight caps the requests one upstream holds (running plus queued in
	// llama-server); past it the shim answers 503. 0 means defaultMaxInFlight.
	MaxInFlight int64 `json:"max_in_flight"`
	// PreferFirstBelow is the two-tier shorthand: the first upstream is a tier of
	// its own filled below this many, the rest the tier under it. 0 (default)
	// spreads every request by fewest in flight. Ignored when Tiers is set.
	PreferFirstBelow int64 `json:"prefer_first_below"`
	// Tiers groups upstreams fastest first and fills them top down (operator,
	// 2026-12-16: "a full tier system in the shim that fills top down"): a request
	// goes to the least busy upstream of the first tier with one holding fewer than
	// its fill_below; a tier with no fill_below takes everything that reaches it.
	// When every tier is at its fill_below, the request is spread over the whole
	// pool by fewest in flight. Use instead of upstream/upstreams.
	Tiers []tierCfg `json:"tiers"`

	pool  []*upstream
	tiers []tier
}

type tierCfg struct {
	Upstreams []string `json:"upstreams"`
	// FillBelow: this tier takes a request while one of its upstreams holds fewer
	// than this many. 0 means no limit: the tier takes every request reaching it.
	FillBelow int64 `json:"fill_below"`
}

type tier struct {
	members   []*upstream
	fillBelow int64
}

type upstream struct {
	url      string
	inFlight atomic.Int64
}

// tierList returns the model's tiers: Tiers as loaded, else the two-tier
// PreferFirstBelow shorthand, else the whole pool as one tier.
func (m modelCfg) tierList() []tier {
	if len(m.tiers) > 0 {
		return m.tiers
	}
	if m.PreferFirstBelow > 0 && len(m.pool) > 1 {
		return []tier{{members: m.pool[:1], fillBelow: m.PreferFirstBelow}, {members: m.pool[1:]}}
	}
	return []tier{{members: m.pool}}
}

// least returns the upstream in us with the fewest requests in flight. A tie goes
// to one of the tied upstreams at random: always taking the first sent it 61% of a
// two-GPU pool's calls under RPG's run98 (2026-12-04), saturating its slots while
// the other GPU had room.
func least(us []*upstream) *upstream {
	var u *upstream
	var best int64
	tied := 0
	for i, c := range us {
		n := c.inFlight.Load()
		switch {
		case i == 0 || n < best:
			u, best, tied = c, n, 1
		case n == best:
			tied++
			if rand.IntN(tied) == 0 { // reservoir sampling: each tied upstream equally likely
				u = c
			}
		}
	}
	return u
}

// claimBelow takes a place on the least busy upstream in us holding fewer than
// limit, atomically, so a burst can't all read "free" at once and pile onto one.
// It returns nil when every upstream in us is at the limit.
func claimBelow(us []*upstream, limit int64) *upstream {
	for {
		var u *upstream
		var best int64
		tied := 0
		for _, c := range us {
			n := c.inFlight.Load()
			if n >= limit {
				continue
			}
			switch {
			case u == nil || n < best:
				u, best, tied = c, n, 1
			case n == best:
				tied++
				if rand.IntN(tied) == 0 {
					u = c
				}
			}
		}
		if u == nil {
			return nil
		}
		if u.inFlight.CompareAndSwap(best, best+1) {
			return u
		}
	}
}

// pick returns an upstream with a place already counted; the caller must call
// done. Tiers fill top down (see Tiers); within a tier the least busy goes first.
func (m modelCfg) pick() (u *upstream, done func()) {
	for _, t := range m.tierList() {
		if t.fillBelow <= 0 {
			u = least(t.members)
			u.inFlight.Add(1)
			return u, func() { u.inFlight.Add(-1) }
		}
		if u = claimBelow(t.members, t.fillBelow); u != nil {
			return u, func() { u.inFlight.Add(-1) }
		}
	}
	u = least(m.pool)
	u.inFlight.Add(1)
	return u, func() { u.inFlight.Add(-1) }
}

// errBusy is returned when every upstream of a model is at max_in_flight.
var errBusy = fmt.Errorf("all upstreams are at max_in_flight; retry shortly")

// admit picks an upstream as pick does, but refuses (errBusy) when even the least
// busy one already holds max_in_flight requests.
func (m modelCfg) admit() (*upstream, func(), error) {
	limit := m.MaxInFlight
	if limit <= 0 {
		limit = defaultMaxInFlight
	}
	u, done := m.pick()
	if u.inFlight.Load() > limit {
		done()
		return nil, nil, errBusy
	}
	return u, done, nil
}

// post sends body to an upstream path, cancelled when ctx (the caller's request) ends.
func post(ctx context.Context, url string, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return client.Do(req)
}

// writeBusy answers 503 with Retry-After for a model at capacity.
func writeBusy(w http.ResponseWriter) {
	w.Header().Set("Retry-After", "1")
	writeErr(w, http.StatusServiceUnavailable, errBusy.Error())
}

type config struct {
	Models map[string]modelCfg `json:"models"`
}

var (
	addr    = envOr("SHIM_ADDR", "0.0.0.0:8190")
	cfgPath = envOr("SHIM_CONFIG", "./config/models.json")
	cfg     config
	client  = &http.Client{Timeout: httpTimeout}
)

func envOr(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func loadConfig() error {
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return fmt.Errorf("parse %s: %w", cfgPath, err)
	}
	if len(cfg.Models) == 0 {
		return fmt.Errorf("%s defines no models", cfgPath)
	}
	for name, m := range cfg.Models {
		m.pool, m.tiers = nil, nil
		if len(m.Tiers) > 0 {
			if m.Upstream != "" || len(m.Upstreams) > 0 {
				return fmt.Errorf("model %q: set tiers or upstream(s), not both", name)
			}
			for i, tc := range m.Tiers {
				if len(tc.Upstreams) == 0 {
					return fmt.Errorf("model %q: tier %d has no upstreams", name, i)
				}
				t := tier{fillBelow: tc.FillBelow}
				for _, u := range tc.Upstreams {
					up := &upstream{url: strings.TrimRight(u, "/")}
					t.members = append(t.members, up)
					m.pool = append(m.pool, up)
				}
				m.tiers = append(m.tiers, t)
			}
		} else {
			urls := m.Upstreams
			if m.Upstream != "" {
				urls = append([]string{m.Upstream}, urls...)
			}
			if len(urls) == 0 {
				return fmt.Errorf("model %q has no upstream", name)
			}
			for _, u := range urls {
				m.pool = append(m.pool, &upstream{url: strings.TrimRight(u, "/")})
			}
		}
		if m.Kind == "" {
			m.Kind = "decision"
		}
		if m.Kind != "decision" && m.Kind != "embeddings" {
			return fmt.Errorf("model %q: kind %q is not decision or embeddings", name, m.Kind)
		}
		cfg.Models[name] = m
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	b, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(b)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{"error": map[string]any{"message": msg, "type": "invalid_request_error"}})
}

func truncate(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

// systemone posts a decision request to the model's llama-server.
func systemone(ctx context.Context, name string, m modelCfg, body map[string]any) (json.RawMessage, int, error) {
	b, _ := json.Marshal(body)
	u, done, err := m.admit()
	if err != nil {
		return nil, http.StatusServiceUnavailable, err
	}
	defer done()
	resp, err := post(ctx, u.url+"/v1/systemone", b)
	if err != nil {
		return nil, http.StatusBadGateway, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return nil, resp.StatusCode, fmt.Errorf("llama-server /v1/systemone -> %d: %s", resp.StatusCode, truncate(string(data), 400))
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, http.StatusBadGateway, fmt.Errorf("llama-server returned non-JSON: %s", truncate(string(data), 200))
	}
	// llama-server echoes its local model path; answer with the public model ID.
	out["model"] = name
	data, _ = json.Marshal(out)
	return data, http.StatusOK, nil
}

func handleModels(w http.ResponseWriter, _ *http.Request) {
	names := make([]string, 0, len(cfg.Models))
	for n := range cfg.Models {
		names = append(names, n)
	}
	sort.Strings(names)
	data := make([]map[string]any, 0, len(names))
	for _, n := range names {
		data = append(data, map[string]any{"id": n, "object": "model", "created": 0, "owned_by": "systemone"})
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// text returns a message's content as plain text (a string, or the text parts of a
// content-part array).
func (m chatMessage) text() string {
	var s string
	if err := json.Unmarshal(m.Content, &s); err == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(m.Content, &parts); err == nil {
		var b strings.Builder
		for _, p := range parts {
			if p.Type == "text" {
				b.WriteString(p.Text)
			}
		}
		return b.String()
	}
	return ""
}

type chatRequest struct {
	Model     string         `json:"model"`
	Messages  []chatMessage  `json:"messages"`
	Stream    bool           `json:"stream"`
	SystemOne map[string]any `json:"systemone"`
}

// decisionBody extracts the /v1/systemone body from a chat request.
func decisionBody(req chatRequest) (map[string]any, error) {
	body := req.SystemOne
	last := -1
	if body == nil {
		for i := len(req.Messages) - 1; i >= 0; i-- {
			if req.Messages[i].Role == "user" {
				last = i
				break
			}
		}
		if last < 0 {
			return nil, fmt.Errorf("no user message; send {\"state\": ..., \"questions\": {...}} as the last user message, or a top-level \"systemone\" object")
		}
		txt := strings.TrimSpace(req.Messages[last].text())
		txt = strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(txt, "```json"), "```"), "```")
		if err := json.Unmarshal([]byte(strings.TrimSpace(txt)), &body); err != nil || body == nil {
			return nil, fmt.Errorf("the last user message must be a JSON object {\"state\": ..., \"questions\": {...}} for a decision model")
		}
	}
	if _, ok := body["questions"].(map[string]any); !ok {
		return nil, fmt.Errorf("the decision request needs a \"questions\" object (noul / choice / score questions)")
	}
	if _, ok := body["state"]; !ok {
		var b strings.Builder
		for i, m := range req.Messages {
			if i == last {
				continue
			}
			if t := strings.TrimSpace(m.text()); t != "" {
				if b.Len() > 0 {
					b.WriteString("\n\n")
				}
				b.WriteString(t)
			}
		}
		if b.Len() > 0 {
			body["state"] = b.String()
		} else {
			body["state"] = nil
		}
	}
	return body, nil
}

func handleChat(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	m, ok := cfg.Models[req.Model]
	if !ok {
		writeErr(w, http.StatusNotFound, fmt.Sprintf("model %q not found; see GET /v1/models", req.Model))
		return
	}
	if m.Kind != "decision" {
		writeErr(w, http.StatusBadRequest, fmt.Sprintf("model %q is an embeddings model; use POST /v1/embeddings", req.Model))
		return
	}
	body, err := decisionBody(req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	answer, status, err := systemone(r.Context(), req.Model, m, body)
	switch {
	case err == errBusy:
		writeBusy(w)
		return
	case err != nil && r.Context().Err() != nil:
		return // the caller hung up; nobody to answer
	case err != nil:
		log.Printf("decision failed (%s): %v", req.Model, err)
		writeErr(w, status, err.Error())
		return
	}
	id := fmt.Sprintf("chatcmpl-so-%d", time.Now().UnixNano())
	created := time.Now().Unix()
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		chunk := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": req.Model,
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		chunk(map[string]any{"role": "assistant", "content": string(answer)}, nil)
		chunk(map[string]any{}, "stop")
		fmt.Fprint(w, "data: [DONE]\n\n")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": req.Model,
		"choices": []any{map[string]any{"index": 0, "finish_reason": "stop",
			"message": map[string]any{"role": "assistant", "content": string(answer)}}},
		"usage": map[string]any{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
	})
}

// handleSystemOne passes a native /v1/systemone body straight through; the model
// is chosen by a "model" field (default: the only model, if there is one).
func handleSystemOne(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	name, _ := body["model"].(string)
	delete(body, "model")
	if name == "" && len(cfg.Models) == 1 {
		for n := range cfg.Models {
			name = n
		}
	}
	m, ok := cfg.Models[name]
	if !ok || m.Kind != "decision" {
		writeErr(w, http.StatusNotFound, fmt.Sprintf("decision model %q not found; see GET /v1/models", name))
		return
	}
	answer, status, err := systemone(r.Context(), name, m, body)
	switch {
	case err == errBusy:
		writeBusy(w)
		return
	case err != nil && r.Context().Err() != nil:
		return
	case err != nil:
		writeErr(w, status, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(answer)
}

// handleEmbeddings passes an OpenAI embeddings request to the model's llama-server
// and answers with the public model ID.
func handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	name, _ := body["model"].(string)
	m, ok := cfg.Models[name]
	if !ok || m.Kind != "embeddings" {
		writeErr(w, http.StatusNotFound, fmt.Sprintf("embeddings model %q not found; see GET /v1/models", name))
		return
	}
	b, _ := json.Marshal(body)
	u, done, err := m.admit()
	if err != nil {
		writeBusy(w)
		return
	}
	defer done()
	resp, err := post(r.Context(), u.url+"/v1/embeddings", b)
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	var out map[string]any
	if resp.StatusCode >= 300 || json.Unmarshal(data, &out) != nil {
		writeErr(w, http.StatusBadGateway, fmt.Sprintf("llama-server /v1/embeddings -> %d: %s", resp.StatusCode, truncate(string(data), 300)))
		return
	}
	out["model"] = name
	writeJSON(w, http.StatusOK, out)
}

func main() {
	if err := loadConfig(); err != nil {
		log.Fatalf("config: %v", err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "models": len(cfg.Models)})
	})
	mux.HandleFunc("GET /v1/models", handleModels)
	mux.HandleFunc("POST /v1/chat/completions", handleChat)
	mux.HandleFunc("POST /v1/systemone", handleSystemOne)
	mux.HandleFunc("POST /v1/embeddings", handleEmbeddings)

	names := make([]string, 0, len(cfg.Models))
	for n, m := range cfg.Models {
		urls := make([]string, 0, len(m.pool))
		for _, u := range m.pool {
			urls = append(urls, u.url)
		}
		names = append(names, n+"->"+strings.Join(urls, "|"))
	}
	sort.Strings(names)
	log.Printf("systemone-shim on %s (%d models: %s)", addr, len(cfg.Models), strings.Join(names, ", "))
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	log.Fatal(srv.ListenAndServe())
}
