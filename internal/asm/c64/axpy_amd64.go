// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c64

import "unsafe"

// AxpyUnitary is
//
//	for i, v := range x {
//		y[i] += alpha * v
//	}
//
//go:nocheckptr
func AxpyUnitary(alpha complex64, x, y []complex64) {
	if !useAVX {
		axpyUnitaryGeneric(alpha, x, y)
		return
	}
	n := min(len(x), len(y))
	f, px, py := newFactor(alpha), ptr(x), ptr(y)
	for ; n >= 16; n -= 16 {
		store4(py, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		store4(py, 4, load4(py, 4).Add(f.mul4(load4(px, 4))))
		store4(py, 8, load4(py, 8).Add(f.mul4(load4(px, 8))))
		store4(py, 12, load4(py, 12).Add(f.mul4(load4(px, 12))))
		px, py = unsafe.Add(px, 16*8), unsafe.Add(py, 16*8)
	}
	if n&8 != 0 {
		store4(py, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		store4(py, 4, load4(py, 4).Add(f.mul4(load4(px, 4))))
		px, py = unsafe.Add(px, 8*8), unsafe.Add(py, 8*8)
	}
	if n&4 != 0 {
		store4(py, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	if n&2 != 0 {
		store2(py, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		px, py = unsafe.Add(px, 2*8), unsafe.Add(py, 2*8)
	}
	if n&1 != 0 {
		store1(py, 0, load1(py, 0).Add(f.mul2(load1(px, 0))))
	}
}

// AxpyUnitaryTo is
//
//	for i, v := range x {
//		dst[i] = alpha*v + y[i]
//	}
//
//go:nocheckptr
func AxpyUnitaryTo(dst []complex64, alpha complex64, x, y []complex64) {
	if !useAVX {
		axpyUnitaryToGeneric(dst, alpha, x, y)
		return
	}
	n := min(len(x), len(y), len(dst))
	f, pd, px, py := newFactor(alpha), ptr(dst), ptr(x), ptr(y)
	for ; n >= 16; n -= 16 {
		store4(pd, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		store4(pd, 4, load4(py, 4).Add(f.mul4(load4(px, 4))))
		store4(pd, 8, load4(py, 8).Add(f.mul4(load4(px, 8))))
		store4(pd, 12, load4(py, 12).Add(f.mul4(load4(px, 12))))
		pd, px, py = unsafe.Add(pd, 16*8), unsafe.Add(px, 16*8), unsafe.Add(py, 16*8)
	}
	if n&8 != 0 {
		store4(pd, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		store4(pd, 4, load4(py, 4).Add(f.mul4(load4(px, 4))))
		pd, px, py = unsafe.Add(pd, 8*8), unsafe.Add(px, 8*8), unsafe.Add(py, 8*8)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(py, 0).Add(f.mul4(load4(px, 0))))
		pd, px, py = unsafe.Add(pd, 4*8), unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(py, 0).Add(f.mul2(load2(px, 0))))
		pd, px, py = unsafe.Add(pd, 2*8), unsafe.Add(px, 2*8), unsafe.Add(py, 2*8)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(py, 0).Add(f.mul2(load1(px, 0))))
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
func AxpyInc(alpha complex64, x, y []complex64, n, incX, incY, ix, iy uintptr) {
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
	for ; n >= 4; n -= 4 {
		qx, qy := unsafe.Add(px, 2*incX*8), unsafe.Add(py, 2*incY*8)
		u := pair(py, incY).Add(f.mul(pair(px, incX)))
		v := pair(qy, incY).Add(f.mul(pair(qx, incX)))
		storePair(py, incY, u)
		storePair(unsafe.Add(py, 2*incY*8), incY, v)
		px, py = unsafe.Add(px, 4*incX*8), unsafe.Add(py, 4*incY*8)
	}
	for ; n != 0; n-- {
		store1(py, 0, load1(py, 0).Add(f.mul(load1(px, 0))))
		px, py = unsafe.Add(px, incX*8), unsafe.Add(py, incY*8)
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
func AxpyIncTo(dst []complex64, incDst, idst uintptr, alpha complex64, x, y []complex64, n, incX, incY, ix, iy uintptr) {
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
	for ; n >= 4; n -= 4 {
		qx, qy := unsafe.Add(px, 2*incX*8), unsafe.Add(py, 2*incY*8)
		u := pair(py, incY).Add(f.mul(pair(px, incX)))
		v := pair(qy, incY).Add(f.mul(pair(qx, incX)))
		storePair(pd, incDst, u)
		storePair(unsafe.Add(pd, 2*incDst*8), incDst, v)
		px, py = unsafe.Add(px, 4*incX*8), unsafe.Add(py, 4*incY*8)
		pd = unsafe.Add(pd, 4*incDst*8)
	}
	for ; n != 0; n-- {
		store1(pd, 0, load1(py, 0).Add(f.mul(load1(px, 0))))
		px, py = unsafe.Add(px, incX*8), unsafe.Add(py, incY*8)
		pd = unsafe.Add(pd, incDst*8)
	}
}
