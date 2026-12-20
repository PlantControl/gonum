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

func TestBoundedSimplexRayUnderflow(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c := []float64{0, 0}, []float64{0, 0, -1}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, delta := range []float64{0x1p-123, 0} {
		// Row two sets x₁ = x₂. Row one then needs x₀ = -delta·2^-1000 x₂.
		a := mat.NewDense(2, 3, []float64{0x1p1000, 0x1p-100, -0x1p-100 + delta, 0, 1, -1})
		s := newBounded(newFactor, c, a, b, l, u, 1e-9)
		want := delta == 0
		if strict, weak := s.rayProof([]float64{0, 1, 1}); strict != want || weak != want {
			t.Errorf("delta=%g: strict=%t weak=%t, want ray=%t", delta, strict, weak, want)
		}
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), []float64{0x1p1000, 1}, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if want {
				if !errors.Is(err, ErrUnbounded) {
					t.Errorf("warm=%t: exact ray, got %+v, %v", start != nil, res, err)
				}
			} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (res.F != 0 || res.X[2] != 0) {
				t.Errorf("warm=%t: singleton feasible set, got %+v, %v", start != nil, res, err)
			}
		}
	}
}
func TestBoundedSimplexRoundedRayTerms(t *testing.T) {
	t.Parallel()
	const small = math.SmallestNonzeroFloat64
	inf := math.Inf(1)
	b, c := []float64{0, 0}, []float64{0, -1, 0}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, ratio := range []float64{.75, 1} {
		// x₂=ratio*x₁. With ratio below 1, x₀ would have to be negative.
		// At working precision small*ratio rounds back to small.
		a := mat.NewDense(2, 3, []float64{0x1p1000, small, -small, 0, -ratio, 1})
		s := newBounded(newFactor, c, a, b, l, u, 1e-9)
		want := ratio == 1
		if strict, weak := s.rayProof([]float64{0, 1, ratio}); strict != want || weak != want {
			t.Errorf("ratio=%g: strict=%t weak=%t, want ray=%t", ratio, strict, weak, want)
		}
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), []float64{0x1p1000, -ratio}, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if want {
				if !errors.Is(err, ErrUnbounded) {
					t.Errorf("warm=%t exact ray got %+v, %v", start != nil, res, err)
				}
			} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (res.F != 0 || res.X[1] != 0) {
				t.Errorf("warm=%t singleton got %+v, %v", start != nil, res, err)
			}
		}
	}
}

func TestCertifyVanishingPrice(t *testing.T) {
	t.Parallel()
	// x=2^1000 satisfies this row. The scaled price 2^-1075 rounds to zero.
	for _, u := range []float64{math.Inf(1), 0x1p1000} {
		a := mat.NewDense(1, 1, []float64{0x1p-423})
		s := newBounded(newFactor, []float64{0}, a, []float64{0x1p577}, []float64{0}, []float64{u}, 0x1p-90)
		if s.certify([]float64{0x1p-652}) || s.weak != nil {
			t.Errorf("upper=%g: certified a feasible row", u)
		}
	}
}
func TestBoundedSimplexTinyRepairCancellation(t *testing.T) {
	t.Parallel()
	const gap = 0x1p-20
	inf := math.Inf(1)
	c, b := make([]float64, 3), []float64{0, -gap}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, delta := range []float64{0x1p-39, 0x1p-40, 0} {
		a := mat.NewDense(2, 3, []float64{-1, 0, 1 + delta, -1, 1, 1})
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), []float64{-1, -1}, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if delta == 0 {
				if !errors.Is(err, ErrInfeasible) {
					t.Errorf("warm=%t: equal columns gave %+v, %v", start != nil, res, err)
				}
				continue
			}
			// x₁=δ*x₂−gap is nonnegative once x₂ reaches gap/δ.
			if err != nil || res.X[2] < gap/delta || res.X[1] < 0 || res.X[0] != (1+delta)*res.X[2] {
				t.Errorf("warm=%t delta=%g feasible row got %+v, %v", start != nil, delta, res, err)
			}
		}
	}
}

func TestBoundedSimplexVanishingRepair(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c := []float64{0, 0}, []float64{0, 0, -1}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, delta := range []float64{0x1p-55, 0} {
		// Even below the dot-product tolerance, x₀=−2⁻¹⁰⁷⁷ x₂ fixes all three variables.
		a := mat.NewDense(2, 3, []float64{0x1p1022, 0x1p-15, -0x1p-15 + delta, 0, 1, -1})
		s := newBounded(newFactor, c, a, b, l, u, 1e-9)
		want := delta == 0
		if strict, weak := s.rayProof([]float64{0, 1, 1}); strict != want || weak != want {
			t.Errorf("delta=%g: strict=%t weak=%t, want ray=%t", delta, strict, weak, want)
		}
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), []float64{0x1p1022, 1}, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if want {
				if !errors.Is(err, ErrUnbounded) {
					t.Errorf("warm=%t exact ray got %+v, %v", start != nil, res, err)
				}
			} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (res.F != 0 || res.X[2] != 0) {
				t.Errorf("warm=%t singleton got %+v, %v", start != nil, res, err)
			}
		}
	}
}
func TestBoundedSimplexOverflowingBounds(t *testing.T) {
	t.Parallel()
	// At the upper corner the exact row is 2^1024−MaxFloat64−4·2^969 = 0.
	a := mat.NewDense(1, 6, []float64{0x1p1023, -math.MaxFloat64, -0x1p969, -0x1p969, -0x1p969, -0x1p969})
	c, b := make([]float64, 6), []float64{0}
	l, u := []float64{2, 0, 0, 0, 0, 0}, []float64{2, 1, 1, 1, 1, 1}
	s := newBounded(newFactor, c, a, b, l, u, 1e-9)
	if s.inconsistentRow() {
		t.Errorf("certified feasible row as inconsistent")
	}
	res, err := BoundedSimplex(c, a, b, l, u, 0)
	if err != nil && !errors.Is(err, ErrSingular) || err == nil && res.F != 0 {
		t.Errorf("feasible overflow gave %+v, %v", res, err)
	}
}

func TestBoundedSimplexOpenSign(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	const gap = 0x1p-24
	c, b := make([]float64, 3), []float64{0, -gap}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, delta := range []float64{0x1p-44, 0x1p-50, 0x1p-52} {
		a := mat.NewDense(2, 3, []float64{-1, 0, 1 + delta, -1, 1, 1})
		res, err := BoundedSimplex(c, a, b, l, u, 0)
		if err != nil && !errors.Is(err, ErrSingular) || err == nil && res.X[2] < gap/delta {
			t.Errorf("delta=%g feasible at x₂=%g, got %+v, %v", delta, gap/delta, res, err)
		}
	}
}

func TestBoundedSimplexLostRaySum(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c := make([]float64, 3), []float64{0, 0, 0, -1}
	l, u := make([]float64, 4), []float64{inf, inf, inf, inf}
	for _, h := range []float64{1, 0x1p40, 0x1p1000, 0x1p1022} {
		for _, delta := range []float64{0, 0x1p-55} {
			// x₁=x₂=x₃ leaves h*x₀+δ*x₃=0 even when 1+δ rounds to 1.
			a := mat.NewDense(3, 4, []float64{h, 1, delta, -1, 0, 1, 0, -1, 0, 0, 1, -1})
			s := newBounded(newFactor, c, a, b, l, u, 1e-9)
			want := delta == 0
			for _, x := range []float64{0, -delta / h} {
				if strict, weak := s.rayProof([]float64{x, 1, 1, 1}); strict != want || weak != want {
					t.Errorf("h=%g δ=%g d₀=%g strict=%t weak=%t, want %t", h, delta, x, strict, weak, want)
				}
			}
			parent, err := BoundedSimplex(c[:3], a.Slice(0, 3, 0, 3), b, l[:3], u[:3], 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, start := range []*Basis{nil, parent.Basis} {
				r, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
				if want {
					if !errors.Is(err, ErrUnbounded) {
						t.Errorf("h=%g warm=%t exact ray: %v, %v", h, start != nil, r, err)
					}
				} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (r.F != 0 || r.X[3] != 0) {
					t.Errorf("h=%g warm=%t singleton: %v, %v", h, start != nil, r, err)
				}
			}
		}
	}
}

func TestBoundedSimplexNearRay(t *testing.T) {
	t.Parallel()
	const normal = 0x1p-1022
	const eta = math.SmallestNonzeroFloat64
	for _, exact := range []bool{false, true} {
		u, r, gap := normal+eta, 1-0x1p-53, 0x1p-42
		if exact {
			u, r, gap = normal, 1, 0
		}
		for _, tc := range []struct {
			name string
			a    *mat.Dense
			d    []float64
		}{
			// (normal+eta)*(1-2^-53) lies less than half eta above normal.
			{"lost product", mat.NewDense(2, 3, []float64{1, u, -normal, 0, 1, -r}), []float64{0, r, 1}},
			{"blocked slack", mat.NewDense(2, 3, []float64{1, 1, -1 + gap, 0, 1, -1}), []float64{0, 1, 1}},
			{"clipped artificial", mat.NewDense(2, 2, []float64{1, -1, 1, -1 + gap}), []float64{1, 1, 0, -gap}},
		} {
			m, n := tc.a.Dims()
			b, c := make([]float64, m), make([]float64, n)
			c[n-1] = -1
			l, h := make([]float64, n), make([]float64, n)
			for j := range h {
				h[j] = math.Inf(1)
			}
			s := newBounded(newFactor, c, tc.a, b, l, h, 1e-9)
			if strict, weak := s.rayProof(tc.d); strict != exact || weak != exact {
				t.Errorf("%s exact=%t: strict=%t weak=%t", tc.name, exact, strict, weak)
			}
			parent, err := BoundedSimplex(c[:n-1], tc.a.Slice(0, m, 0, n-1), b, l[:n-1], h[:n-1], 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, start := range []*Basis{nil, parent.Basis} {
				res, err := BoundedSimplexFrom(start, c, tc.a, b, l, h, 0)
				if exact {
					if !errors.Is(err, ErrUnbounded) {
						t.Errorf("%s warm=%t: exact ray, got %+v %v", tc.name, start != nil, res, err)
					}
				} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (res.F != 0 || res.X[n-1] != 0) {
					t.Errorf("%s warm=%t: singleton, got %+v %v", tc.name, start != nil, res, err)
				}
			}
		}
	}
}

func TestBoundedSimplexCoupledRay(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c, l, h := make([]float64, 2), []float64{0, 0, -1}, make([]float64, 3), []float64{inf, inf, inf}
	q := math.Nextafter(1, inf)
	r := math.Nextafter(1, 0)
	for _, m := range []float64{0x1p-1022, 0x1p-600, 1, 0x1p500} {
		// Row one requires x₂ ≥ q·x₁. Row two gives x₁ = r·x₂.
		// q·r rounds to one but exceeds it, so only the origin is feasible.
		a := mat.NewDense(2, 3, []float64{1, m * q, -m, 0, 1, -r})
		s := newBounded(newFactor, c, a, b, l, h, 1e-9)
		for _, d := range [][]float64{{0, r, 1}, {0, 1, q}, {0, 1, 1}} {
			if strict, weak := s.rayProof(d); strict || weak {
				t.Errorf("scale %g, d=%v: accepted an incompatible direction", m, d)
			}
		}
		p, e := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), b, l[:2], h[:2], 0)
		if e != nil {
			t.Fatal(e)
		}
		for _, parent := range []*Basis{nil, p.Basis} {
			v, err := BoundedSimplexFrom(parent, c, a, b, l, h, 0)
			if err != nil && !errors.Is(err, ErrSingular) || err == nil && (v.F != 0 || v.X[2] != 0) {
				t.Errorf("scale %g warm=%t: singleton got %+v %v", m, parent != nil, v, err)
			}
		}
		// The common ratio 1/3 cannot be represented exactly.
		a = mat.NewDense(2, 3, []float64{1, 3 * m, -m, 0, 3, -1})
		if _, err := BoundedSimplex(c, a, b, l, h, 0); !errors.Is(err, ErrUnbounded) {
			t.Errorf("scale %g: rejected a common ratio: %v", m, err)
		}
	}
}
