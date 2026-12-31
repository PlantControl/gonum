// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"
)

// DotUnitary is
//
//	for i, v := range x {
//		sum += y[i] * v
//	}
//	return sum
//
//go:nocheckptr
func DotUnitary(x, y []float32) (sum float32) {
	n := min(len(x), len(y))
	if n < 8 || !useAVX {
		for i, v := range x[:n] {
			sum += float32(y[i] * v)
		}
		return sum
	}
	px, py := ptr(x), ptr(y)
	var s0 archsimd.Float32x8
	if n >= 32 {
		var s1, s2, s3 archsimd.Float32x8
		for ; n >= 32; n -= 32 {
			s0 = load8(px, 0).MulAdd(load8(py, 0), s0)
			s1 = load8(px, 8).MulAdd(load8(py, 8), s1)
			s2 = load8(px, 16).MulAdd(load8(py, 16), s2)
			s3 = load8(px, 24).MulAdd(load8(py, 24), s3)
			px, py = unsafe.Add(px, 32*4), unsafe.Add(py, 32*4)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&16 != 0 {
		s0 = load8(px, 0).MulAdd(load8(py, 0), s0)
		s0 = load8(px, 8).MulAdd(load8(py, 8), s0)
		px, py = unsafe.Add(px, 16*4), unsafe.Add(py, 16*4)
	}
	if n&8 != 0 {
		s0 = load8(px, 0).MulAdd(load8(py, 0), s0)
		px, py = unsafe.Add(px, 8*4), unsafe.Add(py, 8*4)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&4 != 0 {
		r = load4(px, 0).MulAdd(load4(py, 0), r)
		px, py = unsafe.Add(px, 4*4), unsafe.Add(py, 4*4)
	}
	if n&2 != 0 {
		r = load2(px, 0).MulAdd(load2(py, 0), r)
		px, py = unsafe.Add(px, 2*4), unsafe.Add(py, 2*4)
	}
	if n&1 != 0 {
		r = load1(px, 0).MulAdd(load1(py, 0), r)
	}
	return sum4(r)
}

// DotInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += y[iy] * x[ix]
//		ix += incX
//		iy += incY
//	}
//	return sum
//
//go:nocheckptr
func DotInc(x, y []float32, n, incX, incY, ix, iy uintptr) (sum float32) {
	if n == 0 {
		return 0
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		return DotUnitary(x[ix:ix+n], y[iy:iy+n])
	}
	px, py := unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	var s0, s1, s2, s3 float32
	for ; n >= 4; n -= 4 {
		s0 += float32(*elem(px, 0) * *elem(py, 0))
		s1 += float32(*elem(px, incX) * *elem(py, incY))
		s2 += float32(*elem(px, 2*incX) * *elem(py, 2*incY))
		s3 += float32(*elem(px, 3*incX) * *elem(py, 3*incY))
		px, py = unsafe.Add(px, 4*incX*4), unsafe.Add(py, 4*incY*4)
	}
	for ; n != 0; n-- {
		s0 += float32(*elem(px, 0) * *elem(py, 0))
		px, py = unsafe.Add(px, incX*4), unsafe.Add(py, incY*4)
	}
	return (s0 + s1) + (s2 + s3)
}

// DdotUnitary is
//
//	for i, v := range x {
//		sum += float64(y[i]) * float64(v)
//	}
//	return
//
//go:nocheckptr
func DdotUnitary(x, y []float32) (sum float64) {
	n := min(len(x), len(y))
	if n < 4 || !useAVX {
		for i, v := range x[:n] {
			sum += float64(float64(y[i]) * float64(v))
		}
		return sum
	}
	px, py := ptr(x), ptr(y)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			s0 = wide4(px, 0).MulAdd(wide4(py, 0), s0)
			s1 = wide4(px, 4).MulAdd(wide4(py, 4), s1)
			s2 = wide4(px, 8).MulAdd(wide4(py, 8), s2)
			s3 = wide4(px, 12).MulAdd(wide4(py, 12), s3)
			px, py = unsafe.Add(px, 16*4), unsafe.Add(py, 16*4)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&8 != 0 {
		s0 = wide4(px, 0).MulAdd(wide4(py, 0), s0)
		s0 = wide4(px, 4).MulAdd(wide4(py, 4), s0)
		px, py = unsafe.Add(px, 8*4), unsafe.Add(py, 8*4)
	}
	if n&4 != 0 {
		s0 = wide4(px, 0).MulAdd(wide4(py, 0), s0)
		px, py = unsafe.Add(px, 4*4), unsafe.Add(py, 4*4)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		r = wide2(px, 0).MulAdd(wide2(py, 0), r)
		px, py = unsafe.Add(px, 2*4), unsafe.Add(py, 2*4)
	}
	if n&1 != 0 {
		r = wide1(px, 0).MulAdd(wide1(py, 0), r)
	}
	r = r.ConcatAddPairs(r)
	return r.Elem(0)
}

// DdotInc is
//
//	for i := 0; i < int(n); i++ {
//		sum += float64(y[iy]) * float64(x[ix])
//		ix += incX
//		iy += incY
//	}
//	return sum
//
//go:nocheckptr
func DdotInc(x, y []float32, n, incX, incY, ix, iy uintptr) (sum float64) {
	if n == 0 {
		return 0
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		return DdotUnitary(x[ix:ix+n], y[iy:iy+n])
	}
	px, py := unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	if n < 4 || !useAVX {
		for ; n != 0; n-- {
			sum += float64(float64(*elem(px, 0)) * float64(*elem(py, 0)))
			px, py = unsafe.Add(px, incX*4), unsafe.Add(py, incY*4)
		}
		return sum
	}
	var s0, s1 archsimd.Float64x4
	for ; n >= 8; n -= 8 {
		s0 = widen(quad(px, incX)).MulAdd(widen(quad(py, incY)), s0)
		s1 = widen(quad(unsafe.Add(px, 4*incX*4), incX)).MulAdd(widen(quad(unsafe.Add(py, 4*incY*4), incY)), s1)
		px, py = unsafe.Add(px, 8*incX*4), unsafe.Add(py, 8*incY*4)
	}
	if n >= 4 {
		s0 = widen(quad(px, incX)).MulAdd(widen(quad(py, incY)), s0)
		px, py = unsafe.Add(px, 4*incX*4), unsafe.Add(py, 4*incY*4)
	}
	s0 = s0.Add(s1)
	r := s0.Lo().Add(s0.Hi())
	for n &= 3; n != 0; n-- {
		r = wide1(px, 0).MulAdd(wide1(py, 0), r)
		px, py = unsafe.Add(px, incX*4), unsafe.Add(py, incY*4)
	}
	return r.ConcatAddPairs(r).Elem(0)
}
