// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestBoundedSimplexLinkedRays(t *testing.T) {
	inf := math.Inf(1)
	for _, n := range []int{4, 6, 10} {
		b, c, l, h := make([]float64, n-1), make([]float64, n), make([]float64, n), make([]float64, n)
		c[n-1] = -1
		for j := range h {
			h[j] = inf
		}
		for _, m := range []float64{0x1p-600, 1, 0x1p500} {
			for _, tc := range []struct {
				name          string
				q, a, r, z, w float64
				real          bool
			}{
				{"narrow", math.Nextafter(1, inf), 1, math.Nextafter(1, 0), 1, 1, false},
				{"round", 3, 21, 7, 1, 1, true},
				{"scaled", math.Nextafter(1, inf), 1, math.Nextafter(1, 0), 7, 7, false},
				{"rational", 3, 7, 1, 3, 7, true},
				{"rational near", math.Nextafter(3, inf), 7, 1, 3, 7, false},
			} {
				// The first row requires q*x₁ ≤ x[n-1]. The remaining rows
				// fix the ratio x₁/x[n-1] at r*w/(a*z).
				d := make([]float64, n)
				A := mat.NewDense(n-1, n, nil)
				A.Set(0, 0, 1)
				A.Set(0, 1, m*tc.q)
				A.Set(0, n-1, -m)
				A.Set(1, 1, tc.a)
				A.Set(1, 2, -tc.r)
				A.Set(2, 2, tc.z)
				A.Set(2, 3, -tc.w)
				d[1] = tc.r * tc.w / (tc.a * tc.z)
				d[2] = tc.w / tc.z
				for i := 3; i < n; i++ {
					d[i] = 1
					if i < n-1 {
						A.Set(i, i, 1)
						A.Set(i, i+1, -1)
					}
				}
				s := newBounded(newFactor, c, A, b, l, h, 1e-9)
				if strict, weak := s.rayProof(d); strict != tc.real || weak != tc.real {
					t.Errorf("%s n=%d scale=%g: direct ray strict=%v weak=%v, want %v", tc.name, n, m, strict, weak, tc.real)
				}
				p, e := BoundedSimplex(c[:n-1], A.Slice(0, n-1, 0, n-1), b, l[:n-1], h[:n-1], 0)
				if e != nil {
					t.Fatal(e)
				}
				for _, parent := range []*Basis{nil, p.Basis} {
					v, err := BoundedSimplexFrom(parent, c, A, b, l, h, 0)
					if tc.real {
						if !errors.Is(err, ErrUnbounded) {
							t.Errorf("%s n=%d scale=%g warm=%t: real ray got %+v %v", tc.name, n, m, parent != nil, v, err)
						}
					} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (v.F != 0 || v.X[n-1] != 0) {
						t.Errorf("%s n=%d scale=%g warm=%t: singleton got %+v %v", tc.name, n, m, parent != nil, v, err)
					}
				}
			}
		}
	}
}

func TestBoundedSimplexSplitRay(t *testing.T) {
	inf := math.Inf(1)
	for _, split := range []float64{0x1p-54, 0x1p-52} {
		for _, s1 := range []float64{-1, 1} {
			for _, s2 := range []float64{-1, 1} {
				// x = y and z = y require (1+split)*y = y+split*z.
				// If 1+split rounds down to one, only y=0 is feasible.
				a := mat.NewDense(3, 3, []float64{s1, -(1 + split), s2 * split, s1, -1, 0, 0, -1, s2})
				l, h := make([]float64, 3), []float64{inf, inf, inf}
				if s1 < 0 {
					l[0], h[0] = -inf, 0
				}
				if s2 < 0 {
					l[2], h[2] = -inf, 0
				}
				b, c := make([]float64, 3), []float64{0, -1, 0}
				s := newBounded(newFactor, c, a, b, l, h, 1e-9)
				want := 1+split > 1
				if strict, weak := s.rayProof([]float64{s1, 1, s2}); strict != want || weak != want {
					t.Errorf("split %g signs %g,%g: strict=%v weak=%v want %v", split, s1, s2, strict, weak, want)
				}
				v, err := BoundedSimplex(c, a, b, l, h, 0)
				if want {
					if !errors.Is(err, ErrUnbounded) {
						t.Errorf("split %g signs %g,%g: viable ray %+v %v", split, s1, s2, v, err)
					}
				} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (v.F != 0 || v.X[1] != 0) {
					t.Errorf("split %g signs %g,%g: singleton got %+v %v", split, s1, s2, v, err)
				}
			}
		}
	}
}

func TestBoundedSimplexJoinedRay(t *testing.T) {
	inf := math.Inf(1)
	for _, n := range []int{3, 4, 7} {
		c, b, l, h, d := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
		c[n-1] = -1
		a := mat.NewDense(n, n, nil)
		for j := range n {
			d[j], h[j] = 1, inf
			if j > 0 {
				a.Set(j, j, 1)
				a.Set(j, j-1, -1)
			}
		}
		// All entries of a ray are equal. A single perturbed coefficient
		// among the summed entries therefore forces them all to zero.
		for _, sign := range []float64{-1, 1} {
			for _, x := range []float64{1, math.Nextafter(1, inf), math.Nextafter(1, 0)} {
				a.Set(0, 0, x*sign)
				a.Set(0, 1, sign)
				if n == 3 {
					a.Set(0, 2, -2*sign)
				} else {
					a.Set(0, 2, -sign)
					a.Set(0, 3, -sign)
				}
				s := newBounded(newFactor, c, a, b, l, h, 1e-9)
				if strict, weak := s.rayProof(d); strict != (x == 1) || weak != (x == 1) {
					t.Errorf("n=%d x=%.17g sign=%g: strict=%v weak=%v", n, x, sign, strict, weak)
				}
				v, err := BoundedSimplex(c, a, b, l, h, 0)
				if x == 1 {
					if !errors.Is(err, ErrUnbounded) {
						t.Errorf("n=%d x=%g sign=%g: true ray got %+v %v", n, x, sign, v, err)
					}
				} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (v.F != 0 || v.X[n-1] != 0) {
					t.Errorf("n=%d x=%.17g sign=%g: singleton got %+v %v", n, x, sign, v, err)
				}
			}
		}
	}
}

func TestBoundedSimplexRedundantRay(t *testing.T) {
	inf := math.Inf(1)
	for _, m := range []int{2, 3, 4, 6, 12} {
		b, c := make([]float64, m), []float64{-1, 0}
		l, h := []float64{0, 0}, []float64{inf, inf}
		for _, q := range []float64{1, math.Nextafter(1, inf)} {
			a := mat.NewDense(m, 2, nil)
			for i := range m {
				a.Set(i, 0, 1)
				a.Set(i, 1, -1)
			}
			a.Set(m-1, 1, -q)
			s := newBounded(newFactor, c, a, b, l, h, 1e-9)
			if strict, weak := s.rayProof([]float64{1, 1}); strict != (q == 1) || weak != (q == 1) {
				t.Errorf("%d rows q=%g: strict=%v weak=%v", m, q, strict, weak)
			}
			v, e := BoundedSimplex(c, a, b, l, h, 0)
			if q == 1 {
				if !errors.Is(e, ErrUnbounded) {
					t.Errorf("%d rows: true ray got %+v %v", m, v, e)
				}
			} else if e != nil && !errors.Is(e, ErrSingular) || e == nil && (v.F != 0 || v.X[0] != 0) {
				t.Errorf("%d rows: singleton got %+v %v", m, v, e)
			}
		}
	}
}

func TestBoundedSimplexIdleRayColumn(t *testing.T) {
	inf := math.Inf(1)
	q := math.Nextafter(1, inf)
	b, c, l, h := make([]float64, 3), []float64{0, -1, 0}, make([]float64, 3), []float64{inf, inf, inf}
	for _, a := range []*mat.Dense{
		mat.NewDense(3, 3, []float64{1, -1, 0, 1, -q, 1, 0, 0, 1}),
		mat.NewDense(3, 3, []float64{1, -1, 0, 1, -q, 1, 1, -q, 2}),
	} {
		s := newBounded(newFactor, c, a, b, l, h, 1e-9)
		if strict, weak := s.rayProof([]float64{1, 1, 0}); strict || weak {
			t.Errorf("incompatible movement on a shared column: strict=%v weak=%v", strict, weak)
		}
		v, e := BoundedSimplex(c, a, b, l, h, 0)
		if e != nil && !errors.Is(e, ErrSingular) || e == nil && (v.F != 0 || v.X[1] != 0) {
			t.Errorf("singleton got %+v %v", v, e)
		}
	}
}

func TestBoundedSimplexDeepCancellationRay(t *testing.T) {
	inf := math.Inf(1)
	c, lo, hi := []float64{0, 0, 0, 0, 0, -1}, make([]float64, 6), []float64{inf, inf, inf, inf, inf, inf}
	for _, gap := range []float64{0, 0x1p-150} {
		a := mat.NewDense(5, 6, []float64{
			1, 1, 0x1p-60, gap, -0x1p-60, -1,
			0, 1, 0, 0, 0, -1,
			0, 0, 1, 0, 0, -1,
			0, 0, 0, 1, 0, -1,
			0, 0, 0, 0, 1, -1,
		})
		b := make([]float64, 5)
		s := newBounded(newFactor, c, a, b, lo, hi, 1e-9)
		if strict, weak := s.rayProof([]float64{0, 1, 1, 1, 1, 1}); strict != (gap == 0) || weak != (gap == 0) {
			t.Errorf("gap=%g strict=%t weak=%t", gap, strict, weak)
		}
		parent, err := BoundedSimplex(c[:5], a.Slice(0, 5, 0, 5), b, lo[:5], hi[:5], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, lo, hi, 0)
			if gap == 0 {
				if err != ErrUnbounded {
					t.Errorf("exact warm=%v: %v", start != nil, err)
				}
			} else if err != nil && err != ErrSingular || err == nil && (res.F != 0 || res.X[5] != 0) {
				t.Errorf("gap=%g warm=%t: %+v %v", gap, start != nil, res, err)
			}
		}
	}
}

func TestBoundedSimplexRayProofBudget(t *testing.T) {
	inf := math.Inf(1)
	a := mat.NewDense(2, 3, []float64{1, 1, -1, 1, 1, -1})
	c := []float64{0, -1, 0}
	for _, limit := range []int{0, 1, 2} {
		for _, stop := range []bool{false, true} {
			s := newBounded(newFactor, c, a, make([]float64, 2), make([]float64, 3), []float64{inf, inf, inf}, 1e-9)
			s.limit = limit
			s.stop = func() bool { return stop }
			// x₀+x₁=x₂, x₁=1 needs one extra pivot to make x₀ nonnegative.
			strict, weak := s.rayProof([]float64{1, 1, math.Nextafter(2, 3)})
			want := limit != 0 && !stop
			if strict != want || weak != want || s.iterations > limit || s.iterations > 1 || !want && s.iterations > 0 || want && s.iterations == 0 || stop && limit > 0 && !s.stopped {
				t.Errorf("limit=%d stop=%t: strict=%t weak=%t iterations=%d stopped=%t", limit, stop, strict, weak, s.iterations, s.stopped)
			}
		}
	}
}

func TestBoundedSimplexReversedRaySign(t *testing.T) {
	inf := math.Inf(1)
	b, l, u := []float64{0, 0}, []float64{-inf, 0, 0}, []float64{0, inf, inf}
	for _, gap := range []float64{0, 0x1p-52} {
		// x₀=-x₁/3 and x₂=-3*x₀. The shared solution requires a non-binary ratio.
		a := mat.NewDense(2, 3, []float64{3, 1, 0, 3, 0, 1})
		for _, sign := range []float64{-1, 1} {
			c := []float64{0, 1, -1 + sign*gap}
			s := newBounded(newFactor, c, a, b, l, u, 0x1p-60)
			strict, weak := s.rayProof([]float64{-1. / 3, 1, 1})
			want := gap != 0 && sign < 0
			if strict != want || weak != want {
				t.Errorf("gap=%g strict=%t weak=%t", sign*gap, strict, weak)
			}
		}
	}
}

func TestBoundedSimplexRayPriceCancellation(t *testing.T) {
	const u = 0x1p-60
	inf := math.Inf(1)
	a := mat.NewDense(3, 4, []float64{1, -1, 0, 0, 0, 1, -1, 0, 0, 0, 1, -1})
	for _, last := range []float64{-2 * u, -u, -.5 * u} {
		c := []float64{1, u, -1, last}
		s := newBounded(newFactor, c, a, make([]float64, 3), make([]float64, 4), []float64{inf, inf, inf, inf}, u/8)
		want := last < -u
		if strict, weak := s.rayProof([]float64{1, 1, 1, 1}); strict != want || weak != want {
			t.Errorf("last=%g strict=%t weak=%t", last, strict, weak)
		}
	}
}

func TestBoundedSimplexPublicPriceCancellation(t *testing.T) {
	const u = 0x1p-60
	inf := math.Inf(1)
	a := mat.NewDense(3, 4, []float64{1, -1, 0, 0, 0, 1, -1, 0, 0, 0, 1, -1})
	b := make([]float64, 3)
	l, h := make([]float64, 4), []float64{inf, inf, inf, inf}
	for _, last := range []float64{-2 * u, -u, -0.5 * u} {
		c := []float64{1, u, -1, last}
		basis, e := BoundedSimplex(c[:3], a.Slice(0, 3, 0, 3), b, l[:3], h[:3], u/8)
		if e != nil {
			t.Fatalf("warm basis: %v", e)
		}
		for _, start := range []*Basis{nil, basis.Basis} {
			v, err := BoundedSimplexFrom(start, c, a, b, l, h, u/8)
			if want := last < -u; errors.Is(err, ErrUnbounded) != want || !want && (err != nil || v.F != 0) {
				t.Errorf("last=%g warm=%t: got objective %v, err %v, want unbounded %t", last, start != nil, v.F, err, want)
			}
		}
	}
}
