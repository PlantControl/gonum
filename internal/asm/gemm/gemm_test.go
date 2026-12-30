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
