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

func TestBoundedSimplexRayProofLimit(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	// Increasing x₁ at x=0 needs x₂ to move. The direction check spends
	// a pivot bringing x₂ into its basis before the outer step can proceed.
	a := mat.NewDense(1, 3, []float64{1, 1e-10, -1})
	b, c := []float64{0}, []float64{0, -1, 0}
	l, h := make([]float64, 3), []float64{inf, inf, inf}
	v, err := BoundedSimplex(c[:1], a.Slice(0, 1, 0, 1), b, l[:1], h[:1], 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, start := range []*Basis{v.Basis, nil} {
		for _, bound := range []int{1, 2, 3, 4, 5, 6} {
			got, err := BoundedSimplexLimited(start, c, a, b, l, h, 0, Limits{Pivots: bound})
			if got.Iterations > bound || !errors.Is(err, ErrUnbounded) && !errors.Is(err, ErrIterationLimit) {
				t.Errorf("warm=%t pivots=%d: iterations=%d, %v", start != nil, bound, got.Iterations, err)
			}
		}
		for _, cut := range []int{1, 2, 3, 4, 5, 6} {
			calls := 0
			got, err := BoundedSimplexLimited(start, c, a, b, l, h, 0, Limits{Stop: func() bool { calls++; return calls == cut }})
			if start != nil && cut == 2 && got.Iterations != 0 {
				t.Errorf("stopped before the first verification pivot: took %d pivots", got.Iterations)
			}
			if calls >= cut && (calls != cut || got.Iterations >= cut || !errors.Is(err, ErrIterationLimit)) || calls < cut && !errors.Is(err, ErrUnbounded) {
				t.Errorf("warm=%t stopped after %d calls: calls=%d iterations=%d, %v", start != nil, cut, calls, got.Iterations, err)
			}
		}
		if _, err := BoundedSimplexFrom(start, c, a, b, l, h, 0); !errors.Is(err, ErrUnbounded) {
			t.Errorf("warm=%t: got %v, want ErrUnbounded", start != nil, err)
		}
	}
}
