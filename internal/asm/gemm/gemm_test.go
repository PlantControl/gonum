// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gemm

import (
	"fmt"
	"testing"
)

type float interface{ float32 | float64 }

func TestKernels(t *testing.T) {
	if Float64.MR == 0 {
		t.Skip("no kernel")
	}
	testKernel(t, Float64, Dkernel)
	testKernel(t, Float32, Skernel)
	testPack(t, Float64, DpackRows, DpackCols)
	testPack(t, Float32, SpackRows, SpackCols)
}

// testKernel compares every tile width with a reference loop. The entries are
// small integers, so all results are exact with and without fused operations.
func testKernel[T float](t *testing.T, s Shape, kernel func(nr, k int, a, b, c *T, ldc int)) {
	const guard = 77
	for w := 1; w <= 3; w++ {
		nr := w * s.Lanes
		for _, k := range []int{0, 1, 2, 3, 7, 64} {
			for _, ldc := range []int{nr, nr + 1, nr + 13} {
				t.Run(fmt.Sprintf("%T/%dx%d/k=%d/ldc=%d", T(0), s.MR, nr, k, ldc), func(t *testing.T) {
					a, b := make([]T, s.MR*k+1), make([]T, k*nr+1)
					for i := range a {
						a[i] = T((i*7+3)%11 - 5)
					}
					for i := range b {
						b[i] = T((i*5+1)%13 - 6)
					}
					c := make([]T, 1+(s.MR-1)*ldc+nr+1)
					for i := range c {
						c[i] = guard
					}
					want := append([]T(nil), c...)
					for i := range s.MR {
						for j := range nr {
							for l := range k {
								want[1+i*ldc+j] += a[l*s.MR+i] * b[l*nr+j]
							}
						}
					}
					kernel(nr, k, &a[0], &b[0], &c[1], ldc)
					for i, v := range c {
						if v != want[i] {
							t.Fatalf("c[%d]=%v, want %v", i, v, want[i])
						}
					}
				})
			}
		}
	}
}

// testPack compares the packing routines with loops, with and without one zero
// at each position.
func testPack[T float](t *testing.T, s Shape,
	rows func(k int, a *T, lda int, dst *T, alpha T) (int, bool),
	cols func(k int, a *T, lda int, dst *T, alpha T) bool) {
	const guard = 77
	mr := s.MR
	for _, k := range []int{1, 2, 3, 4, 7, 8, 9, 16, 19} {
		for _, trans := range []bool{false, true} {
			m, n := mr, k
			if trans {
				m, n = k, mr
			}
			for _, lda := range []int{n, n + 3} {
				for zeroAt := -1; zeroAt < m*n; zeroAt++ {
					a := make([]T, (m-1)*lda+n)
					for i := range a {
						a[i] = T(i + 1)
					}
					if zeroAt >= 0 {
						a[zeroAt/n*lda+zeroAt%n] = 0
					}
					dst := make([]T, mr*k+1)
					for i := range dst {
						dst[i] = guard
					}
					done, zero := k, false
					if trans {
						zero = cols(k, &a[0], lda, &dst[0], -2)
					} else {
						done, zero = rows(k, &a[0], lda, &dst[0], -2)
					}
					if done > k || k-done > 7 {
						t.Fatalf("%T k=%d: packed %d columns", T(0), k, done)
					}
					wantZero := false
					for l := range k {
						for r := range mr {
							want := T(guard)
							if l < done {
								if trans {
									want = -2 * a[l*lda+r]
								} else {
									want = -2 * a[r*lda+l]
								}
								wantZero = wantZero || want == 0
							}
							if got := dst[l*mr+r]; got != want {
								t.Fatalf("%T trans=%v k=%d lda=%d: row %d column %d is %v, want %v", T(0), trans, k, lda, r, l, got, want)
							}
						}
					}
					if dst[mr*k] != guard {
						t.Fatalf("%T trans=%v k=%d: write past the panel", T(0), trans, k)
					}
					if zero != wantZero {
						t.Fatalf("%T trans=%v k=%d zeroAt=%d: zero is %v, want %v", T(0), trans, k, zeroAt, zero, wantZero)
					}
				}
			}
		}
	}
}

func BenchmarkKernels(b *testing.B) {
	if Float64.MR == 0 {
		b.Skip("no kernel")
	}
	const k = 256
	for w := 1; w <= 3; w++ {
		nr := w * Float64.Lanes
		b.Run(fmt.Sprintf("float64/%dx%d", Float64.MR, nr), func(b *testing.B) {
			x, y, c := make([]float64, Float64.MR*k), make([]float64, k*nr), make([]float64, Float64.MR*nr)
			for i := 0; i < b.N; i++ {
				Dkernel(nr, k, &x[0], &y[0], &c[0], nr)
			}
			b.ReportMetric(float64(2*Float64.MR*nr*k*b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
		})
	}
}
