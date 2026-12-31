// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"
)

// AxpyUnitary is
//
//	for i, v := range x {
//		y[i] += alpha * v
//	}
//
//go:nocheckptr
func AxpyUnitary(alpha float32, x, y []float32) {
	n := min(len(x), len(y))
	if n < 8 || !useAVX {
		for i, v := range x[:n] {
			y[i] += float32(alpha * v)
		}
		return
	}
	a, px, py := archsimd.BroadcastFloat32x8(alpha), ptr(x), ptr(y)
	for ; n >= 32; n -= 32 {
		store8(py, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		store8(py, 8, load8(px, 8).Mul(a).Add(load8(py, 8)))
		store8(py, 16, load8(px, 16).Mul(a).Add(load8(py, 16)))
		store8(py, 24, load8(px, 24).Mul(a).Add(load8(py, 24)))
		px, py = unsafe.Add(px, 32*4), unsafe.Add(py, 32*4)
	}
	if n&16 != 0 {
		store8(py, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		store8(py, 8, load8(px, 8).Mul(a).Add(load8(py, 8)))
		px, py = unsafe.Add(px, 16*4), unsafe.Add(py, 16*4)
	}
	if n&8 != 0 {
		store8(py, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		px, py = unsafe.Add(px, 8*4), unsafe.Add(py, 8*4)
	}
	if n&4 != 0 {
		store4(py, 0, load4(px, 0).Mul(a.Lo()).Add(load4(py, 0)))
		px, py = unsafe.Add(px, 4*4), unsafe.Add(py, 4*4)
	}
	if n&2 != 0 {
		store2(py, 0, load2(px, 0).Mul(a.Lo()).Add(load2(py, 0)))
		px, py = unsafe.Add(px, 2*4), unsafe.Add(py, 2*4)
	}
	if n&1 != 0 {
		store1(py, 0, load1(px, 0).Mul(a.Lo()).Add(load1(py, 0)))
	}
}

// AxpyUnitaryTo is
//
//	for i, v := range x {
//		dst[i] = alpha*v + y[i]
//	}
//
//go:nocheckptr
func AxpyUnitaryTo(dst []float32, alpha float32, x, y []float32) {
	n := min(len(x), len(y), len(dst))
	if n < 8 || !useAVX {
		for i, v := range x[:n] {
			dst[i] = float32(alpha*v) + y[i]
		}
		return
	}
	a, pd, px, py := archsimd.BroadcastFloat32x8(alpha), ptr(dst), ptr(x), ptr(y)
	for ; n >= 32; n -= 32 {
		store8(pd, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		store8(pd, 8, load8(px, 8).Mul(a).Add(load8(py, 8)))
		store8(pd, 16, load8(px, 16).Mul(a).Add(load8(py, 16)))
		store8(pd, 24, load8(px, 24).Mul(a).Add(load8(py, 24)))
		pd, px, py = unsafe.Add(pd, 32*4), unsafe.Add(px, 32*4), unsafe.Add(py, 32*4)
	}
	if n&16 != 0 {
		store8(pd, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		store8(pd, 8, load8(px, 8).Mul(a).Add(load8(py, 8)))
		pd, px, py = unsafe.Add(pd, 16*4), unsafe.Add(px, 16*4), unsafe.Add(py, 16*4)
	}
	if n&8 != 0 {
		store8(pd, 0, load8(px, 0).Mul(a).Add(load8(py, 0)))
		pd, px, py = unsafe.Add(pd, 8*4), unsafe.Add(px, 8*4), unsafe.Add(py, 8*4)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(px, 0).Mul(a.Lo()).Add(load4(py, 0)))
		pd, px, py = unsafe.Add(pd, 4*4), unsafe.Add(px, 4*4), unsafe.Add(py, 4*4)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(px, 0).Mul(a.Lo()).Add(load2(py, 0)))
		pd, px, py = unsafe.Add(pd, 2*4), unsafe.Add(px, 2*4), unsafe.Add(py, 2*4)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(px, 0).Mul(a.Lo()).Add(load1(py, 0)))
	}
}

// AxpyInc is
//
//	for i := 0; i < int(n); i++ {
//		y[iy] += alpha * x[ix]
//		ix += incX
//		iy += incY
//	}
//
//go:nocheckptr
func AxpyInc(alpha float32, x, y []float32, n, incX, incY, ix, iy uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		AxpyUnitary(alpha, x[ix:ix+n], y[iy:iy+n])
		return
	}
	px, py := unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	for ; n >= 4; n -= 4 {
		*elem(py, 0) += float32(alpha * *elem(px, 0))
		*elem(py, incY) += float32(alpha * *elem(px, incX))
		*elem(py, 2*incY) += float32(alpha * *elem(px, 2*incX))
		*elem(py, 3*incY) += float32(alpha * *elem(px, 3*incX))
		px, py = unsafe.Add(px, 4*incX*4), unsafe.Add(py, 4*incY*4)
	}
	for ; n != 0; n-- {
		*elem(py, 0) += float32(alpha * *elem(px, 0))
		px, py = unsafe.Add(px, incX*4), unsafe.Add(py, incY*4)
	}
}

// AxpyIncTo is
//
//	for i := 0; i < int(n); i++ {
//		dst[idst] = alpha*x[ix] + y[iy]
//		ix += incX
//		iy += incY
//		idst += incDst
//	}
//
//go:nocheckptr
func AxpyIncTo(dst []float32, incDst, idst uintptr, alpha float32, x, y []float32, n, incX, incY, ix, iy uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	checkInc(dst, n, incDst, idst)
	if incX == 1 && incY == 1 && incDst == 1 {
		AxpyUnitaryTo(dst[idst:idst+n], alpha, x[ix:ix+n], y[iy:iy+n])
		return
	}
	pd, px, py := unsafe.Pointer(&dst[idst]), unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	for ; n >= 4; n -= 4 {
		v0 := float32(alpha**elem(px, 0)) + *elem(py, 0)
		v1 := float32(alpha**elem(px, incX)) + *elem(py, incY)
		v2 := float32(alpha**elem(px, 2*incX)) + *elem(py, 2*incY)
		v3 := float32(alpha**elem(px, 3*incX)) + *elem(py, 3*incY)
		*elem(pd, 0), *elem(pd, incDst) = v0, v1
		*elem(pd, 2*incDst), *elem(pd, 3*incDst) = v2, v3
		px, py, pd = unsafe.Add(px, 4*incX*4), unsafe.Add(py, 4*incY*4), unsafe.Add(pd, 4*incDst*4)
	}
	for ; n != 0; n-- {
		*elem(pd, 0) = float32(alpha**elem(px, 0)) + *elem(py, 0)
		px, py, pd = unsafe.Add(px, incX*4), unsafe.Add(py, incY*4), unsafe.Add(pd, incDst*4)
	}
}
