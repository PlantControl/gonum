// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

import "unsafe"

// AxpyUnitary is
//
//	for i, v := range x {
//		y[i] += alpha * v
//	}
//
//go:nocheckptr
func AxpyUnitary(alpha complex128, x, y []complex128) {
	if !useAVX {
		axpyUnitaryGeneric(alpha, x, y)
		return
	}
	n := min(len(x), len(y))
	f, px, py := newFactor(alpha), ptr(x), ptr(y)
	for ; n >= 8; n -= 8 {
		store2(py, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		store2(py, 2, load2(py, 2).Add(f.mul2(load2(px, 2))))
		store2(py, 4, load2(py, 4).Add(f.mul2(load2(px, 4))))
		store2(py, 6, load2(py, 6).Add(f.mul2(load2(px, 6))))
		px, py = unsafe.Add(px, 8*16), unsafe.Add(py, 8*16)
	}
	if n&4 != 0 {
		store2(py, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		store2(py, 2, load2(py, 2).Add(f.mul2(load2(px, 2))))
		px, py = unsafe.Add(px, 4*16), unsafe.Add(py, 4*16)
	}
	if n&2 != 0 {
		store2(py, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		px, py = unsafe.Add(px, 2*16), unsafe.Add(py, 2*16)
	}
	if n&1 != 0 {
		store1(py, 0, load1(py, 0).Add(f.mul1(load1(px, 0))))
	}
}

// AxpyUnitaryTo is
//
//	for i, v := range x {
//		dst[i] = alpha*v + y[i]
//	}
//
//go:nocheckptr
func AxpyUnitaryTo(dst []complex128, alpha complex128, x, y []complex128) {
	if !useAVX {
		axpyUnitaryToGeneric(dst, alpha, x, y)
		return
	}
	n := min(len(x), len(y), len(dst))
	f, pd, px, py := newFactor(alpha), ptr(dst), ptr(x), ptr(y)
	for ; n >= 8; n -= 8 {
		store2(pd, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		store2(pd, 2, load2(py, 2).Add(f.mul2(load2(px, 2))))
		store2(pd, 4, load2(py, 4).Add(f.mul2(load2(px, 4))))
		store2(pd, 6, load2(py, 6).Add(f.mul2(load2(px, 6))))
		pd, px, py = unsafe.Add(pd, 8*16), unsafe.Add(px, 8*16), unsafe.Add(py, 8*16)
	}
	if n&4 != 0 {
		store2(pd, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		store2(pd, 2, load2(py, 2).Add(f.mul2(load2(px, 2))))
		pd, px, py = unsafe.Add(pd, 4*16), unsafe.Add(px, 4*16), unsafe.Add(py, 4*16)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		pd, px, py = unsafe.Add(pd, 2*16), unsafe.Add(px, 2*16), unsafe.Add(py, 2*16)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(py, 0).Add(f.mul1(load1(px, 0))))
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
func AxpyInc(alpha complex128, x, y []complex128, n, incX, incY, ix, iy uintptr) {
	if !useAVX {
		axpyIncGeneric(alpha, x, y, n, incX, incY, ix, iy)
		return
	}
	if n == 0 {
		return
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		AxpyUnitary(alpha, x[ix:ix+n], y[iy:iy+n])
		return
	}
	f, px, py := newHalfFactor(alpha), unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	for ; n >= 2; n -= 2 {
		u := load1(py, 0).Add(f.mul(load1(px, 0)))
		v := load1(unsafe.Add(py, incY*16), 0).Add(f.mul(load1(unsafe.Add(px, incX*16), 0)))
		store1(py, 0, u)
		store1(unsafe.Add(py, incY*16), 0, v)
		px, py = unsafe.Add(px, 2*incX*16), unsafe.Add(py, 2*incY*16)
	}
	if n != 0 {
		store1(py, 0, load1(py, 0).Add(f.mul(load1(px, 0))))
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
func AxpyIncTo(dst []complex128, incDst, idst uintptr, alpha complex128, x, y []complex128, n, incX, incY, ix, iy uintptr) {
	if !useAVX {
		axpyIncToGeneric(dst, incDst, idst, alpha, x, y, n, incX, incY, ix, iy)
		return
	}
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
	f, pd := newHalfFactor(alpha), unsafe.Pointer(&dst[idst])
	px, py := unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	for ; n >= 2; n -= 2 {
		u := load1(py, 0).Add(f.mul(load1(px, 0)))
		v := load1(unsafe.Add(py, incY*16), 0).Add(f.mul(load1(unsafe.Add(px, incX*16), 0)))
		store1(pd, 0, u)
		store1(unsafe.Add(pd, incDst*16), 0, v)
		px, py = unsafe.Add(px, 2*incX*16), unsafe.Add(py, 2*incY*16)
		pd = unsafe.Add(pd, 2*incDst*16)
	}
	if n != 0 {
		store1(pd, 0, load1(py, 0).Add(f.mul(load1(px, 0))))
	}
}
