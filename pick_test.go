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

func TestPickPreferFirstWhileBelow(t *testing.T) {
	m := modelCfg{PreferFirstBelow: 2, pool: []*upstream{{url: "fast"}, {url: "slow1"}, {url: "slow2"}}}
	// The fast upstream takes calls until it holds 2, even with the others idle.
	for want := int64(1); want <= 2; want++ {
		u, _ := m.pick()
		if u.url != "fast" {
			t.Fatalf("call %d went to %s, want fast", want, u.url)
		}
		if got := m.pool[0].inFlight.Load(); got != want {
			t.Fatalf("fast in flight %d, want %d", got, want)
		}
	}
	// Overflow spreads over the least busy.
	u, done := m.pick()
	if u.url == "fast" {
		t.Fatalf("overflow went to fast at its limit")
	}
	done()
	// Once fast drops below the limit it is preferred again.
	m.pool[0].inFlight.Add(-1)
	if u, _ := m.pick(); u.url != "fast" {
		t.Fatalf("went to %s after fast freed a place, want fast", u.url)
	}
}

func TestPickPreferFirstOffByDefault(t *testing.T) {
	m := modelCfg{pool: []*upstream{{url: "a"}, {url: "b"}}}
	m.pool[0].inFlight.Store(1)
	if u, _ := m.pick(); u.url != "b" {
		t.Fatalf("picked %s, want the least busy b without prefer_first_below", u.url)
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
