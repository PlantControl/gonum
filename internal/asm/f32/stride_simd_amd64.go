// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simd && !safe && !noasm && !gccgo

package f32

import (
	"simd"
	"simd/archsimd"
	"unsafe"
)

const hardwareStridedSIMD = true

// Gather only the requested scalar elements. Integer inserts keep their bits
// intact and avoid legacy SSE loads between AVX operations. A full vector load
// followed by Masked would also read the unrelated increment gaps.
func gatherStrided4(x []float32, ix, inc uintptr) archsimd.Float32x4 {
	var value archsimd.Uint32x4
	value = value.SetElem(0, *(*uint32)(unsafe.Pointer(&x[ix])))
	value = value.SetElem(1, *(*uint32)(unsafe.Pointer(&x[ix+inc])))
	value = value.SetElem(2, *(*uint32)(unsafe.Pointer(&x[ix+2*inc])))
	value = value.SetElem(3, *(*uint32)(unsafe.Pointer(&x[ix+3*inc])))
	return value.AsFloat32x4()
}

func axpyIncHardwareSIMD(dst []float32, incDst, idst uintptr, alpha float32, x, y []float32, n, incX, incY, ix, iy uintptr) bool {
	// Native portable 128-bit vectors require only AVX, while this
	// register broadcast requires AVX2 in Go 1.27.1.
	if !archsimd.X86.AVX2() {
		return false
	}
	a := archsimd.BroadcastFloat32x4(alpha)
	for n >= 4 {
		xv := gatherStrided4(x, ix, incX)
		yv := gatherStrided4(y, iy, incY)
		out := xv.Mul(a).Add(yv).AsUint32x4()
		*(*uint32)(unsafe.Pointer(&dst[idst])) = out.Elem(0)
		*(*uint32)(unsafe.Pointer(&dst[idst+incDst])) = out.Elem(1)
		*(*uint32)(unsafe.Pointer(&dst[idst+2*incDst])) = out.Elem(2)
		*(*uint32)(unsafe.Pointer(&dst[idst+3*incDst])) = out.Elem(3)
		ix += 4 * incX
		iy += 4 * incY
		idst += 4 * incDst
		n -= 4
	}
	for ; n > 0; n-- {
		dst[idst] = alpha*x[ix] + y[iy]
		ix += incX
		iy += incY
		idst += incDst
	}
	return true
}

func dotIncHardwareSIMD(x, y []float32, n, incX, incY, ix, iy uintptr) (float32, bool) {
	var acc, acc1 archsimd.Float32x4
	for n >= 8 {
		acc = gatherStrided4(x, ix, incX).Mul(gatherStrided4(y, iy, incY)).Add(acc)
		acc1 = gatherStrided4(x, ix+4*incX, incX).Mul(gatherStrided4(y, iy+4*incY, incY)).Add(acc1)
		ix += 8 * incX
		iy += 8 * incY
		n -= 8
	}
	acc = acc.Add(acc1)
	if n >= 4 {
		acc = gatherStrided4(x, ix, incX).Mul(gatherStrided4(y, iy, incY)).Add(acc)
		ix += 4 * incX
		iy += 4 * incY
		n -= 4
	}
	pair := acc.Add(acc.ConcatPermuteScalars(2, 3, 0, 1, acc))
	sum := pair.Elem(0) + pair.Elem(1)
	for ; n > 0; n-- {
		sum += x[ix] * y[iy]
		ix += incX
		iy += incY
	}
	return sum, true
}

func ddotIncHardwareSIMD(x, y []float32, n, incX, incY, ix, iy uintptr) (float64, bool) {
	if simd.VectorBits() < 256 {
		return 0, false
	}
	var acc, acc1 archsimd.Float64x4
	for n >= 8 {
		acc = gatherStrided4(x, ix, incX).Enlarge().ConvertToFloat64().Mul(gatherStrided4(y, iy, incY).Enlarge().ConvertToFloat64()).Add(acc)
		acc1 = gatherStrided4(x, ix+4*incX, incX).Enlarge().ConvertToFloat64().Mul(gatherStrided4(y, iy+4*incY, incY).Enlarge().ConvertToFloat64()).Add(acc1)
		ix += 8 * incX
		iy += 8 * incY
		n -= 8
	}
	acc = acc.Add(acc1)
	if n >= 4 {
		acc = gatherStrided4(x, ix, incX).Enlarge().ConvertToFloat64().Mul(gatherStrided4(y, iy, incY).Enlarge().ConvertToFloat64()).Add(acc)
		ix += 4 * incX
		iy += 4 * incY
		n -= 4
	}
	pair := acc.Lo().Add(acc.Hi())
	sum := pair.Elem(0) + pair.Elem(1)
	for ; n > 0; n-- {
		sum += float64(x[ix]) * float64(y[iy])
		ix += incX
		iy += incY
	}
	return sum, true
}

// Keep the long positive-span calls outside the checked native leaves so short
// calls do not require those leaves to carry an outgoing-call frame.
func axpyIncPositiveHardwareSIMD(dst []float32, incDst, idst uintptr, alpha float32, x, y []float32, n, incX, incY, ix, iy uintptr) bool {
	if !archsimd.X86.AVX2() || !positiveStrideSIMD(len(x), ix, n, incX) || !positiveStrideSIMD(len(y), iy, n, incY) || !positiveStrideSIMD(len(dst), idst, n, incDst) {
		return false
	}
	axpyIncPositiveSIMD(dst, incDst, idst, alpha, x, y, n, incX, incY, ix, iy)
	return true
}

func dotIncPositiveHardwareSIMD(x, y []float32, n, incX, incY, ix, iy uintptr) (float32, bool) {
	if !positiveStrideSIMD(len(x), ix, n, incX) || !positiveStrideSIMD(len(y), iy, n, incY) {
		return 0, false
	}
	return dotIncPositiveSIMD(x, y, n, incX, incY, ix, iy), true
}

func ddotIncPositiveHardwareSIMD(x, y []float32, n, incX, incY, ix, iy uintptr) (float64, bool) {
	if simd.VectorBits() < 256 || !positiveStrideSIMD(len(x), ix, n, incX) || !positiveStrideSIMD(len(y), iy, n, incY) {
		return 0, false
	}
	return ddotIncPositiveSIMD(x, y, n, incX, incY, ix, iy), true
}
