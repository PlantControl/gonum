// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package c128

import "testing"

func TestScalUnitaryPairTo(t *testing.T) {
	const guard = 99
	for n := range 40 {
		for _, alpha := range []complex128{1, -1, 2 - 3i} {
			x := make([]complex128, n)
			for i := range x {
				x[i] = complex(float64(i-5), float64(7-2*i))
			}
			dst, dsti := make([]complex128, n+1), make([]complex128, n+1)
			dst[n], dsti[n] = guard, guard
			ScalUnitaryPairTo(dst, dsti, alpha, x)
			for i, v := range x {
				if want := alpha * v; dst[i] != want || dsti[i] != 1i*want {
					t.Errorf("n=%d alpha=%v: element %d is %v and %v, want %v and %v", n, alpha, i, dst[i], dsti[i], want, 1i*want)
				}
			}
			if dst[n] != guard || dsti[n] != guard {
				t.Errorf("n=%d: write past the end", n)
			}
		}
	}
}
