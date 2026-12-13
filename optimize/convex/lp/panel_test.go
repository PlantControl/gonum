// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestPivotRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(27, 14))
	for _, dims := range [][2]int{{32, 128}, {47, 143}, {64, 191}, {95, 251}, {192, 1406}} {
		m, n := dims[0], dims[1]
		for _, p := range []string{"sparse", "mixed", "dense"} {
			s, a, rho := pivotFixture(m, n, p)
			for i := range m {
				s.status[n+i] = atLower
			}
			for k := range 25 {
				if k > 16 {
					for i := range m {
						rho[i] = rng.Float64() - .5
						if k%2 == 0 && i%8 != 0 {
							rho[i] = 0
						}
					}
					for j := range n {
						s.status[j] = atLower
						if rng.IntN(7) == 0 {
							s.status[j] = basic
						}
						s.upper[j] = float64(rng.IntN(2))
					}
				}
				s.pivotRow(k % m)
				for j, v := range s.arow {
					if s.status[j] == basic || s.lower[j] == s.upper[j] {
						continue
					}
					var want float64
					if j < n {
						for i, r := range rho {
							want += r * a.At(i, j)
						}
					} else {
						want = rho[j-n]
						if s.b[j-n] < 0 {
							want = -want
						}
					}
					if v != want {
						t.Fatalf("dimensions %v, %s, pivot %d column %d: got %v want %v", dims, p, k, j, v, want)
					}
				}
			}
			if (s.panel == nil) != (p == "sparse") {
				t.Fatalf("unexpected panel choice for %s %v", p, dims)
			}
		}
	}
}

func TestPivotPanelFallback(t *testing.T) {
	s, _, rho := pivotFixture(64, 191, "dense")
	s.index[1], s.index[2] = s.index[2], s.index[1]
	if s.packRows() != nil {
		t.Fatal("packed unsorted column")
	}
	s.index[1], s.index[2] = s.index[2], s.index[1]
	for j := range s.n {
		s.status[j] = basic
	}
	if s.packRows() != nil {
		t.Fatal("packed without live columns")
	}
	for j := range s.n {
		s.status[j] = atLower
	}
	for i := range 16 {
		s.pivotRow(i)
	}
	if s.panel == nil {
		t.Fatal("missing dense panel")
	}
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		rho[17] = v
		s.pivotRow(0)
		if s.panel.product(s) {
			t.Fatal("packed non-finite multiplier")
		}
		for j := range s.n {
			want := s.columnDot(j)
			if s.arow[j] != want && !(math.IsNaN(s.arow[j]) && math.IsNaN(want)) {
				t.Fatalf("fallback at %d", j)
			}
		}
	}
}

func TestPivotPanelNonfiniteColumn(t *testing.T) {
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		s, _, _ := pivotFixture(64, 191, "dense")
		s.value[0] = v
		for i := range 16 {
			s.pivotRow(i)
		}
		if !math.IsNaN(s.arow[0]) || s.panel != nil {
			t.Fatalf("zero times %v: got %v", v, s.arow[0])
		}
	}
}

func TestPivotRounding(t *testing.T) {
	s, _, _ := pivotFixture(64, 191, "mixed")
	for j := range s.n {
		start, end := s.start[j], s.start[j+1]
		if end-start < s.m/8 || s.index[start] >= s.m/2 || s.index[end-1] < s.m/2 {
			continue
		}
		// Fusing the second product gives -2^-54 instead of zero on amd64.
		s.value[start], s.value[end-1] = -1, 1+0x1p-27
		s.rho[s.index[start]], s.rho[s.index[end-1]] = 1, 1-0x1p-27
		p := s.packRows()
		if p == nil || p.rows[s.index[end-1]].at == nil || !p.product(s) {
			t.Fatal("expected a packed column with a sparse contribution")
		}
		if got, want := s.arow[j], s.columnDot(j); got != want {
			t.Errorf("panel and column round differently: got %g, want %g", got, want)
		}
		return
	}
	t.Fatal("no test column")
}
