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

func TestCertifyOverflow(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	a := mat.NewDense(1, 1, []float64{0x1p520})
	for _, test := range []struct {
		upper, y float64
		want     bool
	}{
		{inf, 0x1p520, false},
		{inf, 0x1p500, false},
		{0, 0x1p500, true},
	} {
		s := newBounded(newFactor, []float64{0}, a, []float64{1}, []float64{0}, []float64{test.upper}, 1e-9)
		if got := s.certify([]float64{test.y}); got != test.want || s.weak != nil {
			t.Errorf("upper=%g y=%g: certified=%t weak=%v, want certified=%t", test.upper, test.y, got, s.weak, test.want)
		}
	}
	// The two unit phase-one multipliers overflow their column sum,
	// though x = 2^-1023 satisfies both rows.
	a = mat.NewDense(2, 1, []float64{0x1p1023, 0x1p1023})
	s := newBounded(newFactor, []float64{0}, a, []float64{1, 1}, []float64{0}, []float64{inf}, 1e-9)
	if err := s.solve(); errors.Is(err, ErrInfeasible) || errors.Is(err, ErrUnbounded) || err == nil && s.x[0] != 0x1p-1023 {
		t.Errorf("primal solve: x=%g err=%v, want x=2^-1023 or no verdict", s.x[0], err)
	}
}

func TestSparseCertificateOpenPrice(t *testing.T) {
	t.Parallel()
	inf := math.Inf(1)
	c, b, l, h := make([]float64, 3), []float64{2, 0}, make([]float64, 3), []float64{1, inf, inf}
	for _, v := range []float64{0, -0x1p-50, 0x1p-50, 0x1p-600} {
		// x₀+v*x₁=2 with x₀≤1 and x₁=x₂≥0 is feasible for any v>0.
		a := mat.NewDense(2, 3, []float64{1, v, 0, 0, 1, -1})
		s := newBounded(newFactor, c, a, b, l, h, 1e-9)
		for _, sign := range []float64{-1, 1} {
			y := []float64{sign, -sign * 0x1p-50}
			if got := s.sparseCertificate(y); got != (v <= 0) || s.weak != nil {
				t.Errorf("price=%g y=%v: certificate=%t weak=%v, want %t", v, y, got, s.weak, v <= 0)
			}
		}
	}
}

func TestCertifyCancellingBoundedColumn(t *testing.T) {
	t.Parallel()
	// x=(1,1,1) solves the system. The first column's price is 1.
	// A compensated dot product still loses it in the low part.
	a := mat.NewDense(6, 3, []float64{
		0x1p160, -0x1p160, 0,
		0x1p60, 0, -0x1p60,
		1, 0, 0,
		-0x1p160, 0x1p160, 0,
		-0x1p60, 0, 0x1p60,
		0, 0, 0,
	})
	for _, upper := range []float64{1, math.Inf(1)} {
		for _, sign := range []float64{-1, 1} {
			b := []float64{0, 0, 1, 0, 0, 0}
			y := []float64{sign, sign, sign, sign, sign, sign * 0x1p-50}
			s := newBounded(newFactor, make([]float64, 3), a, b, make([]float64, 3), []float64{upper, 1, 1}, 1e-9)
			if full, trimmed := s.certify(y), s.sparseCertificate(y); full || trimmed || s.weak != nil {
				t.Errorf("upper=%g sign=%g: feasible system; full=%t trimmed=%t weak=%v", upper, sign, full, trimmed, s.weak)
			}
		}
	}
}
