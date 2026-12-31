// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"
)

// ScalUnitary is
//
//	for i := range x {
//		x[i] *= alpha
//	}
//
//go:nocheckptr
func ScalUnitary(alpha float32, x []float32) {
	n := len(x)
	if n < 8 || !useAVX {
		for i := range x {
			x[i] *= alpha
		}
		return
	}
	a, px := archsimd.BroadcastFloat32x8(alpha), ptr(x)
	for ; n >= 32; n -= 32 {
		store8(px, 0, load8(px, 0).Mul(a))
		store8(px, 8, load8(px, 8).Mul(a))
		store8(px, 16, load8(px, 16).Mul(a))
		store8(px, 24, load8(px, 24).Mul(a))
		px = unsafe.Add(px, 32*4)
	}
	if n&16 != 0 {
		store8(px, 0, load8(px, 0).Mul(a))
		store8(px, 8, load8(px, 8).Mul(a))
		px = unsafe.Add(px, 16*4)
	}
	if n&8 != 0 {
		store8(px, 0, load8(px, 0).Mul(a))
		px = unsafe.Add(px, 8*4)
	}
	if n&4 != 0 {
		store4(px, 0, load4(px, 0).Mul(a.Lo()))
		px = unsafe.Add(px, 4*4)
	}
	if n&2 != 0 {
		store2(px, 0, load2(px, 0).Mul(a.Lo()))
		px = unsafe.Add(px, 2*4)
	}
	if n&1 != 0 {
		store1(px, 0, load1(px, 0).Mul(a.Lo()))
	}
}

// ScalUnitaryTo is
//
//	for i, v := range x {
//		dst[i] = alpha * v
//	}
//
//go:nocheckptr
func ScalUnitaryTo(dst []float32, alpha float32, x []float32) {
	n := min(len(x), len(dst))
	if n < 8 || !useAVX {
		for i, v := range x[:n] {
			dst[i] = alpha * v
		}
		return
	}
	a, pd, px := archsimd.BroadcastFloat32x8(alpha), ptr(dst), ptr(x)
	for ; n >= 32; n -= 32 {
		store8(pd, 0, load8(px, 0).Mul(a))
		store8(pd, 8, load8(px, 8).Mul(a))
		store8(pd, 16, load8(px, 16).Mul(a))
		store8(pd, 24, load8(px, 24).Mul(a))
		pd, px = unsafe.Add(pd, 32*4), unsafe.Add(px, 32*4)
	}
	if n&16 != 0 {
		store8(pd, 0, load8(px, 0).Mul(a))
		store8(pd, 8, load8(px, 8).Mul(a))
		pd, px = unsafe.Add(pd, 16*4), unsafe.Add(px, 16*4)
	}
	if n&8 != 0 {
		store8(pd, 0, load8(px, 0).Mul(a))
		pd, px = unsafe.Add(pd, 8*4), unsafe.Add(px, 8*4)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(px, 0).Mul(a.Lo()))
		pd, px = unsafe.Add(pd, 4*4), unsafe.Add(px, 4*4)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(px, 0).Mul(a.Lo()))
		pd, px = unsafe.Add(pd, 2*4), unsafe.Add(px, 2*4)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(px, 0).Mul(a.Lo()))
	}
}

// ScalInc is
//
//	var ix uintptr
//	for i := 0; i < int(n); i++ {
//		x[ix] *= alpha
//		ix += incX
//	}
//
//go:nocheckptr
func ScalInc(alpha float32, x []float32, n, incX uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, incX, 0)
	if incX == 1 {
		ScalUnitary(alpha, x[:n])
		return
	}
	px := unsafe.Pointer(&x[0])
	for ; n >= 4; n -= 4 {
		*elem(px, 0) *= alpha
		*elem(px, incX) *= alpha
		*elem(px, 2*incX) *= alpha
		*elem(px, 3*incX) *= alpha
		px = unsafe.Add(px, 4*incX*4)
	}
	for ; n != 0; n-- {
		*elem(px, 0) *= alpha
		px = unsafe.Add(px, incX*4)
	}
}

// ScalIncTo is
//
//	var idst, ix uintptr
//	for i := 0; i < int(n); i++ {
//		dst[idst] = alpha * x[ix]
//		ix += incX
//		idst += incDst
//	}
//
//go:nocheckptr
func ScalIncTo(dst []float32, incDst uintptr, alpha float32, x []float32, n, incX uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, incX, 0)
	checkInc(dst, n, incDst, 0)
	if incX == 1 && incDst == 1 {
		ScalUnitaryTo(dst[:n], alpha, x[:n])
		return
	}
	pd, px := unsafe.Pointer(&dst[0]), unsafe.Pointer(&x[0])
	for ; n >= 4; n -= 4 {
		*elem(pd, 0) = alpha * *elem(px, 0)
		*elem(pd, incDst) = alpha * *elem(px, incX)
		*elem(pd, 2*incDst) = alpha * *elem(px, 2*incX)
		*elem(pd, 3*incDst) = alpha * *elem(px, 3*incX)
		px, pd = unsafe.Add(px, 4*incX*4), unsafe.Add(pd, 4*incDst*4)
	}
	for ; n != 0; n-- {
		*elem(pd, 0) = alpha * *elem(px, 0)
		px, pd = unsafe.Add(px, incX*4), unsafe.Add(pd, incDst*4)
	}
}
