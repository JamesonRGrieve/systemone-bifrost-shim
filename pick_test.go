// SPDX-License-Identifier: AGPL-3.0-or-later
package main

import (
	"os"
	"testing"
)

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

// threeTiers is a 3090 over two 980s over two 970s, each tier filled below 2.
func threeTiers(lastFill int64) modelCfg {
	up := func(s string) *upstream { return &upstream{url: s} }
	m := modelCfg{tiers: []tier{
		{members: []*upstream{up("3090")}, fillBelow: 2},
		{members: []*upstream{up("980a"), up("980b")}, fillBelow: 2},
		{members: []*upstream{up("970a"), up("970b")}, fillBelow: lastFill},
	}}
	for _, tr := range m.tiers {
		m.pool = append(m.pool, tr.members...)
	}
	return m
}

func TestTiersFillTopDown(t *testing.T) {
	m := threeTiers(2)
	var got []string
	for range 11 {
		u, _ := m.pick()
		got = append(got, u.url[:3])
	}
	// 2 on the 3090, then 4 on the 980s, then 4 on the 970s, then the pool.
	want := []string{"309", "309", "980", "980", "980", "980", "970", "970", "970", "970"}
	for i, w := range want {
		if got[i] != w {
			t.Fatalf("pick %d went to %s, want %s (all: %v)", i, got[i], w, got)
		}
	}
	// Every tier full: the 11th was spread over the whole pool, so exactly one
	// upstream holds 3 and the rest 2.
	threes := 0
	for _, u := range m.pool {
		switch u.inFlight.Load() {
		case 2:
		case 3:
			threes++
		default:
			t.Fatalf("%s holds %d", u.url, u.inFlight.Load())
		}
	}
	if threes != 1 {
		t.Fatalf("%d upstreams hold 3 after the overflow pick, want 1", threes)
	}
}

func TestTiersSpreadWithinTier(t *testing.T) {
	m := threeTiers(2)
	m.tiers[0].members[0].inFlight.Store(2) // 3090 full
	a, _ := m.pick()
	b, _ := m.pick()
	if a.url == b.url || a.url[:3] != "980" || b.url[:3] != "980" {
		t.Fatalf("picks %s then %s, want one on each 980", a.url, b.url)
	}
}

func TestTiersReturnToTopWhenFreed(t *testing.T) {
	m := threeTiers(2)
	m.tiers[0].members[0].inFlight.Store(2)
	if u, _ := m.pick(); u.url[:3] != "980" {
		t.Fatalf("went to %s with the 3090 full, want a 980", u.url)
	}
	m.tiers[0].members[0].inFlight.Add(-1)
	if u, _ := m.pick(); u.url != "3090" {
		t.Fatalf("went to %s after the 3090 freed a place, want 3090", u.url)
	}
}

func TestTiersUnlimitedLastTierAbsorbs(t *testing.T) {
	m := threeTiers(0)
	for _, u := range m.pool[:3] {
		u.inFlight.Store(2) // 3090 and both 980s full
	}
	m.pool[3].inFlight.Store(9)
	if u, _ := m.pick(); u.url != "970b" {
		t.Fatalf("went to %s, want the less busy 970b", u.url)
	}
}

func TestLoadConfigTiers(t *testing.T) {
	dir := t.TempDir()
	write := func(s string) {
		cfgPath = dir + "/models.json"
		cfg = config{}
		if err := os.WriteFile(cfgPath, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"models":{"d1":{"tiers":[{"upstreams":["http://a/"],"fill_below":4},{"upstreams":["http://b","http://c"]}]}}}`)
	if err := loadConfig(); err != nil {
		t.Fatal(err)
	}
	m := cfg.Models["d1"]
	if len(m.pool) != 3 || len(m.tiers) != 2 || m.tiers[0].fillBelow != 4 || m.pool[0].url != "http://a" {
		t.Fatalf("loaded %d upstreams, %d tiers, first fill %d, first url %q", len(m.pool), len(m.tiers), m.tiers[0].fillBelow, m.pool[0].url)
	}
	write(`{"models":{"d1":{"upstream":"http://x","tiers":[{"upstreams":["http://a"]}]}}}`)
	if err := loadConfig(); err == nil {
		t.Fatal("tiers with upstream loaded, want an error")
	}
	write(`{"models":{"d1":{"tiers":[{"upstreams":[]}]}}}`)
	if err := loadConfig(); err == nil {
		t.Fatal("an empty tier loaded, want an error")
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
