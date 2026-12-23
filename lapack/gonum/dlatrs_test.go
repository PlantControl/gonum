// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestDlatrsLowerTailScale(t *testing.T) {
	const big = dlamchP / dlamchS
	a := []float64{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, -2, 1, 0,
		0, 0, 0, 1,
	}
	for _, test := range []struct {
		name      string
		rhs, want []float64
		scale     float64
	}{
		{"first", []float64{0, big / 2, big / 4, 0}, []float64{0, 0.5, 1.25, 0}, 1 / big},
		{"later", []float64{0, big / 4, 3 * big / 4, 0}, []float64{0, 0.5, 2.5, 0}, 2 / big},
		// Scaling against the already solved first entry would erase the last.
		{"solved", []float64{big, 0x1p100, 0, 0x1p-990}, []float64{big, 0x1p100, 0x1p101, 0x1p-990}, 1},
	} {
		for _, diag := range []blas.Diag{blas.Unit, blas.NonUnit} {
			cnorm := make([]float64, 4)
			for _, normin := range []bool{false, true} {
				x := slices.Clone(test.rhs)
				scale := impl.Dlatrs(blas.Lower, blas.NoTrans, diag, normin, 4, a, 4, x, cnorm)
				if scale != test.scale || !slices.Equal(x, test.want) {
					t.Errorf("%s diag=%c normin=%t: scale=%g x=%v, want scale=%g x=%v", test.name, diag, normin, scale, x, test.scale, test.want)
				}
			}
		}
	}
}
