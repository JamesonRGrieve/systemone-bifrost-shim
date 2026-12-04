// SPDX-License-Identifier: AGPL-3.0-or-later
package main

import "testing"

func TestPickLeastInFlight(t *testing.T) {
	m := modelCfg{pool: []*upstream{{url: "a"}, {url: "b"}, {url: "c"}}}
	m.pool[0].inFlight.Store(2)
	m.pool[1].inFlight.Store(1)
	m.pool[2].inFlight.Store(3)
	u, done := m.pick()
	if u.url != "b" {
		t.Fatalf("picked %s, want the least busy b", u.url)
	}
	if got := u.inFlight.Load(); got != 2 {
		t.Fatalf("in flight %d after pick, want 2", got)
	}
	done()
	if got := u.inFlight.Load(); got != 1 {
		t.Fatalf("in flight %d after done, want 1", got)
	}
}

func TestPickSpreadsTies(t *testing.T) {
	m := modelCfg{pool: []*upstream{{url: "a"}, {url: "b"}, {url: "c"}}}
	counts := map[string]int{}
	const n = 30000
	for range n {
		u, done := m.pick()
		counts[u.url]++
		done() // back to all idle: every pick is a three-way tie
	}
	for _, k := range []string{"a", "b", "c"} {
		if c := counts[k]; c < n/3-n/30 || c > n/3+n/30 {
			t.Fatalf("tie share %v, want each near %d", counts, n/3)
		}
	}
}

func TestPickSingle(t *testing.T) {
	m := modelCfg{pool: []*upstream{{url: "only"}}}
	u, done := m.pick()
	defer done()
	if u.url != "only" {
		t.Fatalf("picked %s", u.url)
	}
}
