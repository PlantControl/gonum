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
