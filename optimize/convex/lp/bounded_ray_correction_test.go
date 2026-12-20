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

func TestRecedesClippedBound(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	for _, sign := range []float64{-1, 1} {
		a := mat.NewDense(1, 3, []float64{1, -1, -sign})
		s := newBounded(newFactor, []float64{0, -1, 0}, a, []float64{0}, make([]float64, 3), []float64{inf, inf, 1}, 1e-9)
		if sign > 0 {
			s.x[0], s.x[2] = 1, 1
		}
		const v = 0x1p-33
		d := []float64{1 + v, 1, sign * v}
		if s.recedes(d) {
			t.Errorf("accepted a move out of a bound: %v", d)
		}
		d[0], d[2] = 1, 0
		if !s.recedes(d) {
			t.Errorf("rejected unblocked direction: %v", d)
		}
	}
}

func TestBoundedSimplexRayCorrectionScale(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	c, b := []float64{0, -1, -1}, []float64{0}
	l, u := make([]float64, 3), []float64{inf, inf, inf}
	for _, sign := range []float64{-1, 1} {
		a := mat.NewDense(1, 3, []float64{sign * 0x1p40, sign, sign * 0x1p-60})
		s := newBounded(newFactor, c, a, b, l, u, 1e-9)
		if strict, weak := s.rayProof([]float64{-0x1p-40, 1, 1}); strict || weak {
			t.Errorf("row sign %g: correction hid a positive term", sign)
		}
		res, err := BoundedSimplex(c, a, b, l, u, 0)
		if err != nil && !errors.Is(err, ErrSingular) || err == nil && res.F != 0 {
			t.Errorf("row sign %g: singleton feasible set, got %+v, %v", sign, res, err)
		}
	}
}

func TestBoundedSimplexRayRoundingSlack(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	b, c := []float64{0, 0}, []float64{0, 0, -1, 0}
	l, h := make([]float64, 4), []float64{inf, inf, inf, 0}
	for _, e := range []float64{-0x1p-55, 0x1p-55} {
		// d₀ = 1 − e rounds to one. The fixed variable in the
		// same row does not prevent adjusting this moving slack.
		a := mat.NewDense(2, 4, []float64{1, -1, e, 1, 0, 1, -1, 0})
		s := newBounded(newFactor, c, a, b, l, h, 1e-9)
		if !s.recedes([]float64{1, 1, 1, 0}) {
			t.Errorf("e=%g: rejected a rounded slack", e)
		}
		if _, err := BoundedSimplex(c, a, b, l, h, 0); !errors.Is(err, ErrUnbounded) {
			t.Errorf("e=%g: %v", e, err)
		}
	}
}
