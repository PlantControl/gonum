// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package f32

import (
	"unsafe"

	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// useAVX reports whether the CPU has AVX, which the kernels of package gemm need
// too.
var useAVX = gemm.Float32.MR != 0

//go:noescape
func rotAVX(n uintptr, x, y *float32, c, s float32)

//go:noescape
func swapAVX(n uintptr, x, y *float32)

// SwapUnitary exchanges corresponding elements of x and y.
func SwapUnitary(x, y []float32) {
	if useAVX && len(x) >= 16 && len(y) >= len(x) && disjoint(x, y) {
		swapAVX(uintptr(len(x)), &x[0], &y[0])
		return
	}
	for i, v := range x {
		x[i], y[i] = y[i], v
	}
}

// RotUnitary applies a plane rotation to x and y.
func RotUnitary(x, y []float32, c, s float32) {
	if useAVX && len(x) >= 16 && len(y) >= len(x) && disjoint(x, y) {
		rotAVX(uintptr(len(x)), &x[0], &y[0], c, s)
		return
	}
	for i, vx := range x {
		vy := y[i]
		x[i], y[i] = c*vx+s*vy, c*vy-s*vx
	}
}

// disjoint reports whether x and the first len(x) elements of y do not share
// memory. x must not be empty and y must not be shorter than x.
func disjoint(x, y []float32) bool {
	n := uintptr(len(x)) * unsafe.Sizeof(x[0])
	px, py := uintptr(unsafe.Pointer(&x[0])), uintptr(unsafe.Pointer(&y[0]))
	return px+n <= py || py+n <= px
}
