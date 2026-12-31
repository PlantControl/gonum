// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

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
func ScalUnitary(alpha complex128, x []complex128) {
	n := len(x)
	if !useAVX {
		scalUnitaryGeneric(alpha, x)
		return
	}
	f, px := newFactor(alpha), ptr(x)
	for ; n >= 8; n -= 8 {
		store2(px, 0, f.mul2(load2(px, 0)))
		store2(px, 2, f.mul2(load2(px, 2)))
		store2(px, 4, f.mul2(load2(px, 4)))
		store2(px, 6, f.mul2(load2(px, 6)))
		px = unsafe.Add(px, 8*16)
	}
	if n&4 != 0 {
		store2(px, 0, f.mul2(load2(px, 0)))
		store2(px, 2, f.mul2(load2(px, 2)))
		px = unsafe.Add(px, 4*16)
	}
	if n&2 != 0 {
		store2(px, 0, f.mul2(load2(px, 0)))
		px = unsafe.Add(px, 2*16)
	}
	if n&1 != 0 {
		store1(px, 0, f.mul1(load1(px, 0)))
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
func ScalInc(alpha complex128, x []complex128, n, inc uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, inc, 0)
	if !useAVX {
		scalIncGeneric(alpha, x, n, inc)
		return
	}
	f, px := newHalfFactor(alpha), ptr(x)
	for ; n >= 4; n -= 4 {
		p1, p2, p3 := unsafe.Add(px, inc*16), unsafe.Add(px, 2*inc*16), unsafe.Add(px, 3*inc*16)
		v0, v1, v2, v3 := f.mul(load1(px, 0)), f.mul(load1(p1, 0)), f.mul(load1(p2, 0)), f.mul(load1(p3, 0))
		store1(px, 0, v0)
		store1(p1, 0, v1)
		store1(p2, 0, v2)
		store1(p3, 0, v3)
		px = unsafe.Add(px, 4*inc*16)
	}
	for ; n != 0; n-- {
		store1(px, 0, f.mul(load1(px, 0)))
		px = unsafe.Add(px, inc*16)
	}
}

// DscalUnitary is
//
//	for i, v := range x {
//		x[i] = complex(real(v)*alpha, imag(v)*alpha)
//	}
//
//go:nocheckptr
func DscalUnitary(alpha float64, x []complex128) {
	n := len(x)
	if !useAVX {
		for i, v := range x {
			x[i] = complex(real(v)*alpha, imag(v)*alpha)
		}
		return
	}
	a, px := archsimd.BroadcastFloat64x4(alpha), ptr(x)
	for ; n >= 8; n -= 8 {
		store2(px, 0, load2(px, 0).Mul(a))
		store2(px, 2, load2(px, 2).Mul(a))
		store2(px, 4, load2(px, 4).Mul(a))
		store2(px, 6, load2(px, 6).Mul(a))
		px = unsafe.Add(px, 8*16)
	}
	if n&4 != 0 {
		store2(px, 0, load2(px, 0).Mul(a))
		store2(px, 2, load2(px, 2).Mul(a))
		px = unsafe.Add(px, 4*16)
	}
	if n&2 != 0 {
		store2(px, 0, load2(px, 0).Mul(a))
		px = unsafe.Add(px, 2*16)
	}
	if n&1 != 0 {
		store1(px, 0, load1(px, 0).Mul(a.Lo()))
	}
}

// DscalInc is
//
//	var ix uintptr
//	for i := 0; i < int(n); i++ {
//		x[ix] = complex(real(x[ix])*alpha, imag(x[ix])*alpha)
//		ix += inc
//	}
//
//go:nocheckptr
func DscalInc(alpha float64, x []complex128, n, inc uintptr) {
	if n == 0 {
		return
	}
	checkInc(x, n, inc, 0)
	if !useAVX {
		for ix := uintptr(0); n != 0; n-- {
			x[ix] = complex(real(x[ix])*alpha, imag(x[ix])*alpha)
			ix += inc
		}
		return
	}
	a, px := archsimd.BroadcastFloat64x2(alpha), ptr(x)
	for ; n >= 4; n -= 4 {
		p1, p2, p3 := unsafe.Add(px, inc*16), unsafe.Add(px, 2*inc*16), unsafe.Add(px, 3*inc*16)
		v0, v1, v2, v3 := load1(px, 0).Mul(a), load1(p1, 0).Mul(a), load1(p2, 0).Mul(a), load1(p3, 0).Mul(a)
		store1(px, 0, v0)
		store1(p1, 0, v1)
		store1(p2, 0, v2)
		store1(p3, 0, v3)
		px = unsafe.Add(px, 4*inc*16)
	}
	for ; n != 0; n-- {
		store1(px, 0, load1(px, 0).Mul(a))
		px = unsafe.Add(px, inc*16)
	}
}
