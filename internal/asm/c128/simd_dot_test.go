// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && (!amd64 || goexperiment.simd) && !safe && !noasm && !gccgo

package c128

import (
	"math"
	"simd"
	"testing"
)

func TestSIMDComplexDotOverflowCancellation(t *testing.T) {
	for _, n := range []int{4, 8, 16, 32, 65, 129} {
		x, y := make([]complex128, n), make([]complex128, n)
		v := complex128(complex(math.Ldexp(1, 510), math.Ldexp(1, 510)))
		for i := range x {
			x[i], y[i] = v, v
		}
		for _, conjugate := range []bool{false, true} {
			var want complex128
			for i, v := range x {
				if conjugate {
					v = complex(real(v), -imag(v))
				}
				want += v * y[i]
			}
			got := DotuUnitarySIMD(x, y)
			if conjugate {
				got = DotcUnitarySIMD(x, y)
			}
			if got != want {
				t.Errorf("n=%d conjugate=%t: got %v want %v", n, conjugate, got, want)
			}
		}
	}
}

func TestSIMDComplexStridedDotOverflowCancellation(t *testing.T) {
	for _, n := range []int{4, 8, 16, 32, 65, 129} {
		x, y := make([]complex128, 3*n), make([]complex128, 5*n)
		v := complex128(complex(math.Ldexp(1, 510), math.Ldexp(1, 510)))
		for i := 0; i < n; i++ {
			x[3*i], y[5*i] = v, v
		}
		for _, conjugate := range []bool{false, true} {
			var want complex128
			for i := 0; i < n; i++ {
				v := x[3*i]
				if conjugate {
					v = conj128(v)
				}
				want += v * y[5*i]
			}
			got := DotuIncSIMD(x, y, uintptr(n), 3, 5, 0, 0)
			if conjugate {
				got = DotcIncSIMD(x, y, uintptr(n), 3, 5, 0, 0)
			}
			if got != want {
				t.Fatalf("strided n=%d conjugate=%t: got %v want %v", n, conjugate, got, want)
			}
		}
	}
}

// These finite inputs overflow both the new native grouping and a sequential
// retry. The established portable grouping cancels the large terms first.
func TestSIMDComplexPortableGroupingRecovery(t *testing.T) {
	if simd.Emulated() || simd.VectorBits() != 512 {
		t.Skip("512-bit grouping regression")
	}
	m := float64(0.75 * math.MaxFloat64)
	for _, conjugate := range []bool{false, true} {
		n := 16
		x, y := make([]complex128, 2*n), make([]complex128, 2*n)
		for i := 0; i < n; i++ {
			y[2*i] = 1
		}
		for _, i := range []int{0, 1, 4, 5} {
			x[2*i] = complex(m, 0)
			x[2*(i+8)] = complex(-m, 0)
		}
		got := DotuIncSIMD(x, y, uintptr(n), 2, 2, 0, 0)
		if conjugate {
			got = DotcIncSIMD(x, y, uintptr(n), 2, 2, 0, 0)
		}
		if got != 0 {
			t.Errorf("strided conjugate=%t: got %v want 0", conjugate, got)
		}
		pattern := []float64{m, m, 0, 0, 0, -m, m, -m, 0, -m, 0, 0}
		x, y = make([]complex128, len(pattern)), make([]complex128, len(pattern))
		for i, v := range pattern {
			x[i], y[i] = complex(v, 0), 1
		}
		got = DotuUnitarySIMD(x, y)
		if conjugate {
			got = DotcUnitarySIMD(x, y)
		}
		if got != 0 {
			t.Errorf("unitary conjugate=%t: got %v want 0", conjugate, got)
		}
	}
}

// Fusing one product with the real subtraction changes an overflowing separate
// product into a finite result. A retry based only on the fused output cannot
// recover the established classification for this finite-input case.
func TestSIMDComplexAxpyProductOverflowClassification(t *testing.T) {
	const alpha complex128 = 2 + 0.5i
	value := complex(float64(0.52*math.MaxFloat64), float64(0.13*math.MaxFloat64))
	want := alpha * value
	if !math.IsInf(float64(real(want)), 1) || math.IsInf(float64(imag(want)), 0) {
		t.Fatal("overflow fixture has wrong classification")
	}
	for _, n := range []int{4, 31, 65} {
		x, y, dst := make([]complex128, 2*n), make([]complex128, 3*n), make([]complex128, 5*n)
		for i := range x {
			x[i] = value
		}
		AxpyUnitaryToSIMD(dst[:n], alpha, x[:n], y[:n])
		for i := 0; i < n; i++ {
			if dst[i] != want {
				t.Errorf("unitary n=%d i=%d: got %v want %v", n, i, dst[i], want)
			}
		}
		AxpyIncToSIMD(dst, 5, 0, alpha, x, y, uintptr(n), 2, 3, 0, 0)
		for i := 0; i < n; i++ {
			if dst[5*i] != want {
				t.Errorf("strided n=%d i=%d: got %v want %v", n, i, dst[5*i], want)
			}
		}
	}
}
