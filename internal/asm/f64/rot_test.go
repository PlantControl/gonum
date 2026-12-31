// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package f64

import (
	"slices"
	"testing"
)

// TestRotSwapUnitary compares with element by element loops, also for slices
// that share memory.
func TestRotSwapUnitary(t *testing.T) {
	for n := range 40 {
		for _, offset := range []int{1, 5, n, n + 3} {
			data := make([]float64, 2*n+6)
			for i := range data {
				data[i] = float64(i*i%23 - 11)
			}
			want := slices.Clone(data)
			x, y := want[:n], want[offset:offset+n]
			for i, vx := range x {
				vy := y[i]
				x[i] = 2*vx + 3*vy
				y[i] = 2*vy - 3*vx
			}
			got := slices.Clone(data)
			RotUnitary(got[:n], got[offset:offset+n], 2, 3)
			if !slices.Equal(got, want) {
				t.Errorf("rotation n=%d offset=%d: got %v, want %v", n, offset, got, want)
			}

			want = slices.Clone(data)
			x, y = want[:n], want[offset:offset+n]
			for i := range x {
				x[i], y[i] = y[i], x[i]
			}
			got = slices.Clone(data)
			SwapUnitary(got[:n], got[offset:offset+n])
			if !slices.Equal(got, want) {
				t.Errorf("swap n=%d offset=%d: got %v, want %v", n, offset, got, want)
			}
		}
	}
}
