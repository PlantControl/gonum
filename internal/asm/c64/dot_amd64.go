// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c64

import (
	"simd/archsimd"
	"unsafe"
)

// DotcUnitary is
//
//	for i, v := range x {
//		sum += y[i] * conj(v)
//	}
//	return sum
func DotcUnitary(x, y []complex64) (sum complex64) {
	if !useAVX {
		return dotcUnitaryGeneric(x, y)
	}
	sums, diffs := dotUnitary(x, y)
	return complex(sums.Elem(0), diffs.Elem(2))
}

// DotcInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += y[iy] * conj(x[ix])
//		ix += incX
//		iy += incY
//	}
//	return sum
func DotcInc(x, y []complex64, n, incX, incY, ix, iy uintptr) (sum complex64) {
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
	return complex(sums.Elem(0), diffs.Elem(2))
}

// DotuUnitary is
//
//	for i, v := range x {
//		sum += y[i] * v
//	}
//	return sum
func DotuUnitary(x, y []complex64) (sum complex64) {
	if !useAVX {
		return dotuUnitaryGeneric(x, y)
	}
	sums, diffs := dotUnitary(x, y)
	return complex(diffs.Elem(0), sums.Elem(2))
}

// DotuInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += y[iy] * x[ix]
//		ix += incX
//		iy += incY
//	}
//	return sum
func DotuInc(x, y []complex64, n, incX, incY, ix, iy uintptr) (sum complex64) {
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
	return complex(diffs.Elem(0), sums.Elem(2))
}

// dotUnitary returns the sums and the differences of
//
//	Σ real(x[i])*real(y[i]) and Σ imag(x[i])*imag(y[i]),
//	Σ real(x[i])*imag(y[i]) and Σ imag(x[i])*real(y[i])
//
// in the elements 0 and 2.
//
//go:nocheckptr
func dotUnitary(x, y []complex64) (sums, diffs archsimd.Float32x4) {
	n := min(len(x), len(y))
	s := swapIndex()
	px, py := ptr(x), ptr(y)
	var r0, i0 archsimd.Float32x8
	if n >= 16 {
		var r1, r2, r3, i1, i2, i3 archsimd.Float32x8
		for ; n >= 16; n -= 16 {
			u, v := load4(px, 0), load4(py, 0)
			r0 = u.MulAdd(v, r0)
			i0 = u.MulAdd(swap4(v, s), i0)
			u, v = load4(px, 4), load4(py, 4)
			r1 = u.MulAdd(v, r1)
			i1 = u.MulAdd(swap4(v, s), i1)
			u, v = load4(px, 8), load4(py, 8)
			r2 = u.MulAdd(v, r2)
			i2 = u.MulAdd(swap4(v, s), i2)
			u, v = load4(px, 12), load4(py, 12)
			r3 = u.MulAdd(v, r3)
			i3 = u.MulAdd(swap4(v, s), i3)
			px, py = unsafe.Add(px, 16*8), unsafe.Add(py, 16*8)
		}
		r0, i0 = r0.Add(r1).Add(r2.Add(r3)), i0.Add(i1).Add(i2.Add(i3))
	}
	for ; n >= 4; n -= 4 {
		u, v := load4(px, 0), load4(py, 0)
		r0 = u.MulAdd(v, r0)
		i0 = u.MulAdd(swap4(v, s), i0)
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	r, i := r0.Lo().Add(r0.Hi()), i0.Lo().Add(i0.Hi())
	if n&2 != 0 {
		u, v := load2(px, 0), load2(py, 0)
		r = u.MulAdd(v, r)
		i = u.MulAdd(swap2(v, s), i)
		px, py = unsafe.Add(px, 2*8), unsafe.Add(py, 2*8)
	}
	if n&1 != 0 {
		u, v := load1(px, 0), load1(py, 0)
		r = u.MulAdd(v, r)
		i = u.MulAdd(swap2(v, s), i)
	}
	return combine(r, i)
}

// combine adds and subtracts the neighboring elements of r and i.
func combine(r, i archsimd.Float32x4) (sums, diffs archsimd.Float32x4) {
	r, i = r.Add(r.HiToLo()), i.Add(i.HiToLo())
	return r.ConcatAddPairs(i), r.ConcatSubPairs(i)
}

// dotInc is dotUnitary for strided vectors.
//
//go:nocheckptr
func dotInc(px, py unsafe.Pointer, n, incX, incY uintptr) (sums, diffs archsimd.Float32x4) {
	s := swapIndex()
	var r0, r1, i0, i1 archsimd.Float32x4
	for ; n >= 4; n -= 4 {
		u, v := pair(px, incX), pair(py, incY)
		r0 = u.MulAdd(v, r0)
		i0 = u.MulAdd(swap2(v, s), i0)
		px, py = unsafe.Add(px, 2*incX*8), unsafe.Add(py, 2*incY*8)
		u, v = pair(px, incX), pair(py, incY)
		r1 = u.MulAdd(v, r1)
		i1 = u.MulAdd(swap2(v, s), i1)
		px, py = unsafe.Add(px, 2*incX*8), unsafe.Add(py, 2*incY*8)
	}
	if n >= 2 {
		u, v := pair(px, incX), pair(py, incY)
		r0 = u.MulAdd(v, r0)
		i0 = u.MulAdd(swap2(v, s), i0)
		px, py = unsafe.Add(px, 2*incX*8), unsafe.Add(py, 2*incY*8)
	}
	if n&1 != 0 {
		u, v := load1(px, 0), load1(py, 0)
		r1 = u.MulAdd(v, r1)
		i1 = u.MulAdd(swap2(v, s), i1)
	}
	return combine(r0.Add(r1), i0.Add(i1))
}
