// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

import (
	"simd/archsimd"
	"unsafe"
)

// DotcUnitary is
//
//	for i, v := range x {
//		sum += y[i] * cmplx.Conj(v)
//	}
//	return sum
func DotcUnitary(x, y []complex128) (sum complex128) {
	if !useAVX {
		return dotcUnitaryGeneric(x, y)
	}
	sums, diffs := dotUnitary(x, y)
	return complex(sums.Elem(0), diffs.Elem(1))
}

// DotcInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += y[iy] * cmplx.Conj(x[ix])
//		ix += incX
//		iy += incY
//	}
//	return sum
func DotcInc(x, y []complex128, n, incX, incY, ix, iy uintptr) (sum complex128) {
	if !useAVX {
		return dotcIncGeneric(x, y, n, incX, incY, ix, iy)
	}
	if n == 0 {
		return 0
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		return DotcUnitary(x[ix:ix+n], y[iy:iy+n])
	}
	sums, diffs := dotInc(unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy]), n, incX, incY)
	return complex(sums.Elem(0), diffs.Elem(1))
}

// DotuUnitary is
//
//	for i, v := range x {
//		sum += y[i] * v
//	}
//	return sum
func DotuUnitary(x, y []complex128) (sum complex128) {
	if !useAVX {
		return dotuUnitaryGeneric(x, y)
	}
	sums, diffs := dotUnitary(x, y)
	return complex(diffs.Elem(0), sums.Elem(1))
}

// DotuInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += y[iy] * x[ix]
//		ix += incX
//		iy += incY
//	}
//	return sum
func DotuInc(x, y []complex128, n, incX, incY, ix, iy uintptr) (sum complex128) {
	if !useAVX {
		return dotuIncGeneric(x, y, n, incX, incY, ix, iy)
	}
	if n == 0 {
		return 0
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		return DotuUnitary(x[ix:ix+n], y[iy:iy+n])
	}
	sums, diffs := dotInc(unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy]), n, incX, incY)
	return complex(diffs.Elem(0), sums.Elem(1))
}

// dotUnitary returns the sums and the differences of
//
//	Σ real(x[i])*real(y[i]) and Σ imag(x[i])*imag(y[i]),
//	Σ real(x[i])*imag(y[i]) and Σ imag(x[i])*real(y[i])
//
// in the elements 0 and 1.
//
//go:nocheckptr
func dotUnitary(x, y []complex128) (sums, diffs archsimd.Float64x2) {
	n := min(len(x), len(y))
	s := swapIndex()
	px, py := ptr(x), ptr(y)
	var r0, i0 archsimd.Float64x4
	if n >= 8 {
		var r1, r2, r3, i1, i2, i3 archsimd.Float64x4
		for ; n >= 8; n -= 8 {
			u, v := load2(px, 0), load2(py, 0)
			r0 = u.MulAdd(v, r0)
			i0 = u.MulAdd(swap2(v, s), i0)
			u, v = load2(px, 2), load2(py, 2)
			r1 = u.MulAdd(v, r1)
			i1 = u.MulAdd(swap2(v, s), i1)
			u, v = load2(px, 4), load2(py, 4)
			r2 = u.MulAdd(v, r2)
			i2 = u.MulAdd(swap2(v, s), i2)
			u, v = load2(px, 6), load2(py, 6)
			r3 = u.MulAdd(v, r3)
			i3 = u.MulAdd(swap2(v, s), i3)
			px, py = unsafe.Add(px, 8*16), unsafe.Add(py, 8*16)
		}
		r0, i0 = r0.Add(r1).Add(r2.Add(r3)), i0.Add(i1).Add(i2.Add(i3))
	}
	for ; n >= 2; n -= 2 {
		u, v := load2(px, 0), load2(py, 0)
		r0 = u.MulAdd(v, r0)
		i0 = u.MulAdd(swap2(v, s), i0)
		px, py = unsafe.Add(px, 2*16), unsafe.Add(py, 2*16)
	}
	r, i := r0.Lo().Add(r0.Hi()), i0.Lo().Add(i0.Hi())
	if n&1 != 0 {
		u, v := load1(px, 0), load1(py, 0)
		r = u.MulAdd(v, r)
		i = u.MulAdd(swap1(v, s), i)
	}
	return combine(r, i)
}

// combine adds and subtracts the neighboring elements of r and i.
func combine(r, i archsimd.Float64x2) (sums, diffs archsimd.Float64x2) {
	return r.ConcatAddPairs(i), r.ConcatSubPairs(i)
}

// dotInc is dotUnitary for strided vectors.
//
//go:nocheckptr
func dotInc(px, py unsafe.Pointer, n, incX, incY uintptr) (sums, diffs archsimd.Float64x2) {
	s := swapIndex()
	var r0, r1, i0, i1 archsimd.Float64x4
	for ; n >= 4; n -= 4 {
		u, v := pair(px, incX), pair(py, incY)
		r0 = u.MulAdd(v, r0)
		i0 = u.MulAdd(swap2(v, s), i0)
		u, v = pair(unsafe.Add(px, 2*incX*16), incX), pair(unsafe.Add(py, 2*incY*16), incY)
		r1 = u.MulAdd(v, r1)
		i1 = u.MulAdd(swap2(v, s), i1)
		px, py = unsafe.Add(px, 4*incX*16), unsafe.Add(py, 4*incY*16)
	}
	r0, i0 = r0.Add(r1), i0.Add(i1)
	r, i := r0.Lo().Add(r0.Hi()), i0.Lo().Add(i0.Hi())
	for ; n != 0; n-- {
		u, v := load1(px, 0), load1(py, 0)
		r = u.MulAdd(v, r)
		i = u.MulAdd(swap1(v, s), i)
		px, py = unsafe.Add(px, incX*16), unsafe.Add(py, incY*16)
	}
	return combine(r, i)
}
