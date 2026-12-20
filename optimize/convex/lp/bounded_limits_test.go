// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"errors"
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestBoundedSimplexFiniteRayBlocker(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	for _, k := range []float64{1e-10, 1e-14} {
		a := mat.NewDense(2, 3, []float64{1, 0, k, 0, 1, -1e6})
		b, c := []float64{1, 0}, []float64{0, 0, -1}
		l, u := make([]float64, 3), []float64{inf, inf, inf}
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), b, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if err != nil || math.Abs(1+k*res.F) > 1e-12 {
				t.Errorf("coefficient %g, warm %t: f=%g, %v, want %g", k, start != nil, res.F, err, -1/k)
				continue
			}
			if err := checkKKT(c, a, b, l, u, res, 1e-9); err != nil {
				t.Error(err)
			}
		}
	}
}

func TestBoundedSimplexTinyFlipBlocker(t *testing.T) {
	t.Parallel()
	a := mat.NewDense(1, 2, []float64{1, 1e-10})
	b, c := []float64{0}, []float64{0, -1}
	l, u := []float64{0, 0}, []float64{math.Inf(1), 1e4}
	res, err := BoundedSimplex(c, a, b, l, u, 0)
	if err != nil || res.F != 0 || res.X[0] != 0 || res.X[1] != 0 {
		t.Fatalf("got %v, %v, want origin", res, err)
	}
	if err := checkKKT(c, a, b, l, u, res, 1e-9); err != nil {
		t.Error(err)
	}
}

func TestBoundedSimplexClippedCancellation(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(2, 3, []float64{1e6, 1, -1 + 1e-7, 0, 1, -1})
	b, c := []float64{0, 0}, []float64{0, 0, -1}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), []float64{1e6 + 1, 1}, l[:2], u[:2], 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, start := range []*Basis{nil, parent.Basis} {
		res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
		if err != nil || res.F != 0 || res.X[0] != 0 || res.X[1] != 0 || res.X[2] != 0 {
			t.Errorf("warm %t: got %v, %v, want origin", start != nil, res, err)
			continue
		}
		if err := checkKKT(c, a, b, l, u, res, 1e-8); err != nil {
			t.Error(err)
		}
	}
}

func TestBoundedSimplexTinyDualRepair(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(2, 3, []float64{1, 0, 1e-10, 0, 1, -1e-10})
	b, c := []float64{1 + 1e-5, 0}, []float64{0, 0, 0}
	l, u := make([]float64, 3), []float64{1, inf, inf}
	res, err := BoundedSimplex(c, a, b, l, u, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkKKT(c, a, b, l, u, res, 1e-9); err != nil {
		t.Error(err)
	}
}

func TestBoundedSimplexStopAfterWeakVerdict(t *testing.T) {
	t.Parallel()
	start, err := BoundedSimplex([]float64{-1}, mat.NewDense(1, 1, []float64{1e6}), []float64{1e6}, []float64{0}, []float64{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	stop := func() bool {
		calls++
		return calls == 2
	}
	_, err = BoundedSimplexLimited(start.Basis, []float64{-1, 0}, mat.NewDense(1, 2, []float64{1e6, 1e-4}), []float64{1e6 + 1}, []float64{0, 0}, []float64{1, math.Inf(1)}, 0, Limits{Stop: stop})
	if calls != 2 || !errors.Is(err, ErrIterationLimit) {
		t.Fatalf("Stop called %d times, got %v, want two calls and ErrIterationLimit", calls, err)
	}
}

func TestBoundedSimplexTinyPivotBeforeRegular(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(2, 3, []float64{1, 0, 1e-10, 0, 1, 1})
	c, b, l, u := []float64{0, 0, -1}, []float64{0, 1e4}, make([]float64, 3), []float64{inf, inf, inf}
	start, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), b, l[:2], u[:2], 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, parent := range []*Basis{nil, start.Basis} {
		res, err := BoundedSimplexFrom(parent, c, a, b, l, u, 0)
		if err != nil || res.F != 0 {
			t.Errorf("warm %t: f=%g, %v, want 0", parent != nil, res.F, err)
			continue
		}
		if err := checkKKT(c, a, b, l, u, res, 1e-9); err != nil {
			t.Error(err)
		}
	}
}

func TestBoundedSimplexTinyRepairLargeGap(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(2, 3, []float64{1, 0, 1e-10, 0, 1, -1e-10})
	c, b, l, u := make([]float64, 3), []float64{2, 0}, make([]float64, 3), []float64{1, inf, inf}
	res, err := BoundedSimplex(c, a, b, l, u, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkKKT(c, a, b, l, u, res, 1e-9); err != nil {
		t.Error(err)
	}
}

func TestBoundedSimplexPivotCapAfterWeakVerdict(t *testing.T) {
	t.Parallel()
	start, err := BoundedSimplex([]float64{-1}, mat.NewDense(1, 1, []float64{1e6}), []float64{1e6}, []float64{0}, []float64{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = BoundedSimplexLimited(start.Basis, []float64{-1, 0}, mat.NewDense(1, 2, []float64{1e6, 1e-4}), []float64{1e6 + 1}, []float64{0, 0}, []float64{1, math.Inf(1)}, 0, Limits{Pivots: 1})
	if !errors.Is(err, ErrIterationLimit) {
		t.Fatalf("one pivot: %v, want ErrIterationLimit", err)
	}
}

func TestBoundedSimplexPlantedClippedDirection(t *testing.T) {
	t.Parallel()
	for _, seed := range []uint64{281, 671} {
		spread := 6.0
		if seed == 281 {
			spread = 4
		}
		ray := make([]float64, 29)
		p := plantedWithRay(rand.New(rand.NewPCG(seed, 8002)), 8, 20, plantUnbounded, spread, 0, ray)
		if !p.hasRay(ray[:len(p.c)]) {
			t.Fatalf("seed %d: invalid planted ray", seed)
		}
		if _, err := BoundedSimplex(p.c, p.a, p.b, p.lower, p.upper, 0); !errors.Is(err, ErrUnbounded) {
			t.Errorf("seed %d: %v, want ErrUnbounded", seed, err)
		}

		res, err := p.primal()
		if bad := p.check(plantUnbounded, res, err); bad != nil {
			t.Errorf("seed %d: %v", seed, bad)
		}
	}
}

func TestBoundedSimplexVanishingRayEntry(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	for _, e := range []int{800, 1000} {
		a := mat.NewDense(2, 3, []float64{math.Ldexp(1, e), 0, 0x1p-100, 0, 1, -0x1p40})
		b, c := []float64{0, 0}, []float64{0, 0, -0x1p40}
		l, u := make([]float64, 3), []float64{inf, inf, inf}
		s := newBounded(newFactor, c, a, b, l, u, 1e-9)
		if strong, weak := s.rayProof([]float64{0, 0x1p40, 1}); strong || weak {
			t.Errorf("2^%d: accepted a one-sided residual", e)
		}
		parent, err := BoundedSimplex(c[:2], a.Slice(0, 2, 0, 2), b, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if err != nil && !errors.Is(err, ErrSingular) || err == nil && (res.F != 0 || res.X[2] != 0) {
				t.Errorf("2^%d warm %t: singleton feasible set, got %v, %v", e, start != nil, res, err)
			}
		}
	}
}

func TestBoundedSimplexBoxedRow(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(2, 4, []float64{1, -2, 0, 0, 0, 3, -1, 1})
	l := []float64{-1, 0, 0, 0}
	u := []float64{1, 1, inf, inf}
	for _, rhs := range []float64{-4, -3, 1, 2} {
		s := newBounded(newFactor, make([]float64, 4), a, []float64{rhs, 1e12}, l, u, 1e-9)
		if got := s.inconsistentRow(); got != (rhs < -3 || rhs > 1) {
			t.Errorf("RHS %g: inconsistent=%t", rhs, got)
		}
	}
}

func TestBoundedSimplexSmallOpenPrice(t *testing.T) {
	t.Parallel()
	for _, k := range []int{-34, -40, -53, -80, -520} {
		for _, sign := range []float64{-1, 1} {
			lo, hi := 0., math.Inf(1)
			if sign < 0 {
				lo, hi = -hi, 0
			}
			a := mat.NewDense(2, 2, []float64{math.Ldexp(sign, k), 0, -1, 1})
			c, b, l, u := []float64{0, 0}, []float64{0x1p-20, 0}, []float64{lo, lo}, []float64{hi, hi}
			got, err := BoundedSimplex(c, a, b, l, u, 0)
			want := math.Ldexp(sign, -20-k)
			if err != nil || len(got.X) != 2 || got.X[0] != want || got.X[1] != want {
				t.Errorf("exponent %d, sign %g: got %+v %v, want [%g %g]", k, sign, got, err, want, want)
			}
			if sign > 0 {
				u[0] = want / 2
			} else {
				l[0] = want / 2
			}
			if _, err = BoundedSimplex(c, a, b, l, u, 0); !errors.Is(err, ErrInfeasible) {
				t.Errorf("exponent %d, sign %g: finite blocker, got %v", k, sign, err)
			}
		}
	}
}

func TestBoundedSimplexScaledRay(t *testing.T) {
	t.Parallel()
	p := planted(rand.New(rand.NewPCG(231, 40002)), 40, 120, plantUnbounded, 4, 0)
	v, err := BoundedSimplex(p.c, p.a, p.b, p.lower, p.upper, 0)
	if !errors.Is(err, ErrUnbounded) {
		t.Fatalf("seed 231: %+v %v", v, err)
	}
	for _, lim := range []Limits{{Pivots: v.Iterations - 1}, {Stop: func() bool { return true }}} {
		res, err := BoundedSimplexLimited(nil, p.c, p.a, p.b, p.lower, p.upper, 0, lim)
		if !errors.Is(err, ErrIterationLimit) || lim.Pivots > 0 && res.Iterations > lim.Pivots || lim.Stop != nil && res.Iterations != 0 {
			t.Errorf("limited: %+v %v", res, err)
		}
	}
}

func TestBoundedSimplexOpenRestart(t *testing.T) {
	t.Parallel()
	for _, seed := range []uint64{22, 93, 103} {
		c, a, b, l, u := zeroRowsLP(seed, 150, 600, true)
		if _, err := BoundedSimplex(c, a, b, l, u, 0); !errors.Is(err, ErrUnbounded) {
			t.Errorf("seed %d: %v, want ErrUnbounded", seed, err)
		}
	}
}

func TestBoundedSimplexColumnScaledRay(t *testing.T) {
	t.Parallel()
	p := planted(rand.New(rand.NewPCG(610, 20002)), 20, 60, plantUnbounded, 6, 3)
	v, err := BoundedSimplex(p.c, p.a, p.b, p.lower, p.upper, 0)
	if !errors.Is(err, ErrUnbounded) {
		t.Fatalf("seed 610: %+v, %v", v, err)
	}
	calls := 0
	stop := func() bool { calls++; return calls == v.Iterations }
	limited, err := BoundedSimplexLimited(nil, p.c, p.a, p.b, p.lower, p.upper, 0, Limits{Stop: stop})
	if !errors.Is(err, ErrIterationLimit) || limited.Iterations >= v.Iterations || calls != v.Iterations {
		t.Errorf("stop after %d calls: got %+v, %v, calls=%d", v.Iterations, limited, err, calls)
	}
}

// The final coefficient of a planted column can differ by one ulp when
// the generator fuses a product with the subtraction. Freeze the decisive
// rows from seeds 281 and 671 so every architecture tests both LPs.
func TestBoundedSimplexClippedOneULP(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c := make([]float64, 3), []float64{0, 0, 0, -1}
	l, h := make([]float64, 4), []float64{inf, inf, inf, inf}
	for _, tc := range []struct {
		seed                int
		p, q, z, a, u, r, v float64
	}{
		{281, -0.6728181616110285, -0.00040925782611746643, 0x1.0f9fa580933b8p+0, 0.10318748042434293, 0.16264715846453887, 0.038047248266991025, 0.047773313306626354},
		{671, -4.067891533134618e-05, 0.011067247322763901, -0x1.698eaefc3aac9p-7, 3.721589223379554e-06, 4.47981178754614e-06, 0.9295457518847421, 0.9308538453841656},
	} {
		for _, z := range []float64{tc.z, math.Nextafter(tc.z, -inf)} {
			// With x₃=1 the first variable is −(z + p·u/a + q·v/r).
			rat := func(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }
			sum := rat(z)
			sum.Add(sum, new(big.Rat).Mul(rat(tc.p), new(big.Rat).Quo(rat(tc.u), rat(tc.a))))
			sum.Add(sum, new(big.Rat).Mul(rat(tc.q), new(big.Rat).Quo(rat(tc.v), rat(tc.r))))
			realRay := z != tc.z
			if sum.Sign() == 0 || realRay != (sum.Sign() < 0) {
				t.Fatalf("seed %d: bad fixture at %g", tc.seed, z)
			}
			A := mat.NewDense(3, 4, []float64{1, tc.p, tc.q, z, 0, tc.a, 0, -tc.u, 0, 0, tc.r, -tc.v})
			parent, err := BoundedSimplex(c[:3], A.Slice(0, 3, 0, 3), b, l[:3], h[:3], 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, start := range []*Basis{nil, parent.Basis} {
				v, err := BoundedSimplexFrom(start, c, A, b, l, h, 0)
				if realRay {
					if !errors.Is(err, ErrUnbounded) {
						t.Errorf("seed %d warm=%t: want ErrUnbounded, got %v", tc.seed, start != nil, err)
					}
				} else if err != nil && !errors.Is(err, ErrSingular) || err == nil && (v.F != 0 || v.X[3] != 0) {
					t.Errorf("seed %d warm=%t: singleton returned %+v %v", tc.seed, start != nil, v, err)
				}
			}
		}
	}
}
