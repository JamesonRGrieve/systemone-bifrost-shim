// SPDX-License-Identifier: AGPL-3.0-or-later
package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestAdmitRefusesWhenFull(t *testing.T) {
	m := modelCfg{MaxInFlight: 2, pool: []*upstream{{url: "a"}, {url: "b"}}}
	m.pool[0].inFlight.Store(2)
	m.pool[1].inFlight.Store(1)
	u, done, err := m.admit()
	if err != nil || u.url != "b" {
		t.Fatalf("admit = %v, %v; want b with room", u, err)
	}
	// b now holds 2: both are full.
	if _, _, err := m.admit(); err != errBusy {
		t.Fatalf("admit on a full pool = %v, want errBusy", err)
	}
	if got := m.pool[1].inFlight.Load(); got != 2 {
		t.Fatalf("refused admit left b at %d, want 2", got)
	}
	done()
}

func TestAdmitDefaultLimit(t *testing.T) {
	m := modelCfg{pool: []*upstream{{url: "a"}}}
	m.pool[0].inFlight.Store(defaultMaxInFlight - 1)
	_, done, err := m.admit()
	if err != nil {
		t.Fatalf("admit at the default limit: %v", err)
	}
	if _, _, err := m.admit(); err != errBusy {
		t.Fatalf("admit past the default limit = %v, want errBusy", err)
	}
	done()
}

// A caller that hangs up cancels the upstream request instead of holding it to
// the shim's own timeout.
func TestCallerHangUpCancelsUpstream(t *testing.T) {
	cancelled := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Go's server watches for a hang-up only once the body is read, as a real upstream does.
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-time.After(10 * time.Second):
		}
	}))
	defer up.Close()
	m := modelCfg{pool: []*upstream{{url: up.URL}}}
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() {
		_, _, err := systemone(ctx, "d1", m, map[string]any{"state": "x"})
		errc <- err
	}()
	time.Sleep(100 * time.Millisecond)
	cancel()
	select {
	case <-cancelled:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream request was not cancelled when the caller hung up")
	}
	if err := <-errc; err == nil {
		t.Fatal("systemone returned no error for a cancelled call")
	}
	if got := m.pool[0].inFlight.Load(); got != 0 {
		t.Fatalf("in flight %d after the cancelled call, want 0", got)
	}
}
