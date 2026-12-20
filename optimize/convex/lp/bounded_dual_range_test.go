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

func TestBoundedSimplexDualOverflow(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, l, u := []float64{1 + 0x1p-20, 0}, make([]float64, 4), []float64{1, inf, inf, inf}
	for _, tc := range []struct{ a, cost float64 }{{0x1p-520, 0x1p513}, {0x1p-31, 0x1p1000}} {
		a := mat.NewDense(2, 4, []float64{
			1, 0, tc.a, tc.a / 2,
			0, 1, -tc.a, -tc.a / 2,
		})
		parent, err := BoundedSimplex([]float64{0, 0}, a.Slice(0, 2, 0, 2), []float64{1, 0}, l[:2], u[:2], 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, start := range []*Basis{nil, parent.Basis} {
			// Both ratios overflow, but the second column of the pair
			// is twice as cheap for the same change in the first row.
			c := []float64{0, 0, tc.cost, tc.cost / 4}
			res, err := BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if !errors.Is(err, ErrSingular) || res.X != nil || res.Dual != nil || res.Basis != nil {
				t.Errorf("a=%g warm=%t: got %+v, %v, want no verdict", tc.a, start != nil, res, err)
			}
			c[2], c[3] = 4, 1
			res, err = BoundedSimplexFrom(start, c, a, b, l, u, 0)
			if err != nil || res.F != 0x1p-19/tc.a || res.Dual[0] != 2/tc.a || res.Dual[1] != 0 {
				t.Errorf("a=%g warm=%t: finite costs: got %+v, %v", tc.a, start != nil, res, err)
			}
		}
	}
}

func TestBoundedSimplexPriceOverflow(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	for _, tc := range []struct{ a, c0, c1 float64 }{
		{4, 0x1p1023, 0},          // Reduced cost overflows.
		{1, 0x1.8p1023, 0x1p1023}, // Only its tolerance overflows.
	} {
		a := mat.NewDense(1, 2, []float64{1, tc.a})
		res, err := BoundedSimplex([]float64{tc.c0, tc.c1}, a, []float64{1}, []float64{0, 0}, []float64{inf, inf}, 0)
		if errors.Is(err, ErrSingular) {
			continue
		}
		if err != nil || res.F != tc.c1/tc.a || res.X[0] != 0 || res.X[1] != 1/tc.a {
			t.Errorf("case %+v: got %+v, %v", tc, res, err)
		}
	}
}
