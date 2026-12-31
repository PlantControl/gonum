// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/lapack"
)

// TestDlasrLeftVariableRows checks that the sequence of row rotations rounds
// like the reference loops, which do not use fused multiply-add on AMD64.
func TestDlasrLeftVariableRows(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 1))
	for _, m := range []int{2, 3, 10} {
		for _, n := range []int{15, 16, 17, 31, 32, 37} {
			for _, special := range []float64{1, 0, math.Inf(1), math.NaN(), math.MaxFloat64} {
				for _, direct := range []lapack.Direct{lapack.Forward, lapack.Backward} {
					lda := n + 3
					c, s := make([]float64, m-1), make([]float64, m-1)
					for i := range c {
						s[i], c[i] = math.Sincos(rnd.Float64() * 7)
					}
					got := make([]float64, m*lda)
					for i := range got {
						got[i] = rnd.NormFloat64()
					}
					got[lda+n/2] = special
					want := append([]float64(nil), got...)
					for i := range m - 1 {
						j := i
						if direct == lapack.Backward {
							j = m - 2 - i
						}
						for k := range n {
							upper, lower := want[j*lda+k], want[(j+1)*lda+k]
							want[(j+1)*lda+k] = c[j]*lower - s[j]*upper
							want[j*lda+k] = s[j]*lower + c[j]*upper
						}
					}
					Implementation{}.Dlasr(blas.Left, lapack.Variable, direct, m, n, c, s, got, lda)
					for i, v := range got {
						if v != want[i] && !(math.IsNaN(v) && math.IsNaN(want[i])) {
							t.Fatalf("m=%d n=%d direct=%c special=%v: element %d is %v, want %v", m, n, direct, special, i, v, want[i])
						}
					}
				}
			}
		}
	}
}
