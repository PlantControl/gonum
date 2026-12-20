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

func TestBoundedSimplexSolutionRange(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		a, b, c, x, f float64
		overflow      bool
	}{
		{0x1p-520, 0x1p520, 0, 0, 0, true},
		{0x1p-520, 0x1p503, 0, 0x1p1023, 0, false},
		{1, 2, 0x1p1023, 0, 0, true},
		{1, 1, 0x1p1023, 1, 0x1p1023, false},
		{1, 0x1p1023, 0, 0x1p1023, 0, false},
	} {
		a := mat.NewDense(1, 1, []float64{test.a})
		got, err := BoundedSimplex([]float64{test.c}, a, []float64{test.b}, []float64{0}, []float64{math.Inf(1)}, 0)
		if test.overflow {
			if !errors.Is(err, ErrSingular) || got.X != nil || got.Dual != nil || got.Basis != nil {
				t.Errorf("a=%g b=%g c=%g: got %+v, %v, want ErrSingular", test.a, test.b, test.c, got, err)
			}
		} else if err != nil || len(got.X) != 1 || got.X[0] != test.x || got.F != test.f {
			t.Errorf("a=%g b=%g c=%g: got %+v, %v, want x=%g f=%g", test.a, test.b, test.c, got, err, test.x, test.f)
		}
	}
}
