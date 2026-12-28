// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build amd64 && !noasm && !gccgo && !safe

package c64

// hasSSE3 reports whether the CPU supports SSE3. The assembly kernels read it.
var hasSSE3 = cpuHasSSE3()

func cpuHasSSE3() bool

// The functions below replace the assembly kernels on CPUs without SSE3.
// Like those kernels, the unitary ones stop at the end of the shorter input.

func axpyUnitaryGeneric(alpha complex64, x, y []complex64) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		y[i] += alpha * v
	}
}

func axpyUnitaryToGeneric(dst []complex64, alpha complex64, x, y []complex64) {
	x = x[:min(len(x), len(y), len(dst))]
	for i, v := range x {
		dst[i] = alpha*v + y[i]
	}
}

func axpyIncGeneric(alpha complex64, x, y []complex64, n, incX, incY, ix, iy uintptr) {
	for i := 0; i < int(n); i++ {
		y[iy] += alpha * x[ix]
		ix += incX
		iy += incY
	}
}

func axpyIncToGeneric(dst []complex64, incDst, idst uintptr, alpha complex64, x, y []complex64, n, incX, incY, ix, iy uintptr) {
	for i := 0; i < int(n); i++ {
		dst[idst] = alpha*x[ix] + y[iy]
		ix += incX
		iy += incY
		idst += incDst
	}
}

func dotcUnitaryGeneric(x, y []complex64) (sum complex64) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		sum += y[i] * conj(v)
	}
	return sum
}

func dotcIncGeneric(x, y []complex64, n, incX, incY, ix, iy uintptr) (sum complex64) {
	for i := 0; i < int(n); i++ {
		sum += y[iy] * conj(x[ix])
		ix += incX
		iy += incY
	}
	return sum
}

func dotuUnitaryGeneric(x, y []complex64) (sum complex64) {
	x = x[:min(len(x), len(y))]
	for i, v := range x {
		sum += y[i] * v
	}
	return sum
}

func dotuIncGeneric(x, y []complex64, n, incX, incY, ix, iy uintptr) (sum complex64) {
	for i := 0; i < int(n); i++ {
		sum += y[iy] * x[ix]
		ix += incX
		iy += incY
	}
	return sum
}
