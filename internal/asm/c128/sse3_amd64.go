// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build amd64 && !noasm && !gccgo && !safe

package c128

import "math/cmplx"

// hasSSE3 reports whether the CPU supports SSE3. The assembly kernels read it.
var hasSSE3 = cpuHasSSE3()

func cpuHasSSE3() bool

// The functions below replace the assembly kernels on CPUs without SSE3.
// Like those kernels, the unitary ones stop at the end of the shorter input.

func axpyUnitaryGeneric(alpha complex128, x, y []complex128) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		y[i] += alpha * v
	}
}

func axpyUnitaryToGeneric(dst []complex128, alpha complex128, x, y []complex128) {
	x = x[:min(len(x), len(y), len(dst))]
	for i, v := range x {
		dst[i] = alpha*v + y[i]
	}
}

func axpyIncGeneric(alpha complex128, x, y []complex128, n, incX, incY, ix, iy uintptr) {
	for i := 0; i < int(n); i++ {
		y[iy] += alpha * x[ix]
		ix += incX
		iy += incY
	}
}

func axpyIncToGeneric(dst []complex128, incDst, idst uintptr, alpha complex128, x, y []complex128, n, incX, incY, ix, iy uintptr) {
	for i := 0; i < int(n); i++ {
		dst[idst] = alpha*x[ix] + y[iy]
		ix += incX
		iy += incY
		idst += incDst
	}
}

func dotcUnitaryGeneric(x, y []complex128) (sum complex128) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		sum += y[i] * cmplx.Conj(v)
	}
	return sum
}

func dotcIncGeneric(x, y []complex128, n, incX, incY, ix, iy uintptr) (sum complex128) {
	for i := 0; i < int(n); i++ {
		sum += y[iy] * cmplx.Conj(x[ix])
		ix += incX
		iy += incY
	}
	return sum
}

func dotuUnitaryGeneric(x, y []complex128) (sum complex128) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		sum += y[i] * v
	}
	return sum
}

func dotuIncGeneric(x, y []complex128, n, incX, incY, ix, iy uintptr) (sum complex128) {
	for i := 0; i < int(n); i++ {
		sum += y[iy] * x[ix]
		ix += incX
		iy += incY
	}
	return sum
}

func scalUnitaryGeneric(alpha complex128, x []complex128) {
	for i := range x {
		x[i] *= alpha
	}
}

func scalIncGeneric(alpha complex128, x []complex128, n, inc uintptr) {
	var ix uintptr
	for i := 0; i < int(n); i++ {
		x[ix] *= alpha
		ix += inc
	}
}
