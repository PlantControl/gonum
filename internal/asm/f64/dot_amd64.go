// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f64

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
func DotUnitary(x, y []float64) (sum float64) {
	n := min(len(x), len(y))
	if n < 4 || !useAVX {
		for i, v := range x[:n] {
			sum += float64(y[i] * v)
		}
		return sum
	}
	px, py := ptr(x), ptr(y)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			s0 = load4(px, 0).MulAdd(load4(py, 0), s0)
			s1 = load4(px, 4).MulAdd(load4(py, 4), s1)
			s2 = load4(px, 8).MulAdd(load4(py, 8), s2)
			s3 = load4(px, 12).MulAdd(load4(py, 12), s3)
			px, py = unsafe.Add(px, 16*8), unsafe.Add(py, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&8 != 0 {
		s0 = load4(px, 0).MulAdd(load4(py, 0), s0)
		s0 = load4(px, 4).MulAdd(load4(py, 4), s0)
		px, py = unsafe.Add(px, 8*8), unsafe.Add(py, 8*8)
	}
	if n&4 != 0 {
		s0 = load4(px, 0).MulAdd(load4(py, 0), s0)
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		r = load2(px, 0).MulAdd(load2(py, 0), r)
		px, py = unsafe.Add(px, 2*8), unsafe.Add(py, 2*8)
	}
	if n&1 != 0 {
		r = load1(px, 0).MulAdd(load1(py, 0), r)
	}
	return sum2(r)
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
func DotInc(x, y []float64, n, incX, incY, ix, iy uintptr) (sum float64) {
	if n == 0 {
		return 0
	}
	checkInc(x, n, incX, ix)
	checkInc(y, n, incY, iy)
	if incX == 1 && incY == 1 {
		return DotUnitary(x[ix:ix+n], y[iy:iy+n])
	}
	px, py := unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy])
	var s0, s1, s2, s3 float64
	for ; n >= 4; n -= 4 {
		s0 += float64(*elem(px, 0) * *elem(py, 0))
		s1 += float64(*elem(px, incX) * *elem(py, incY))
		s2 += float64(*elem(px, 2*incX) * *elem(py, 2*incY))
		s3 += float64(*elem(px, 3*incX) * *elem(py, 3*incY))
		px, py = unsafe.Add(px, 4*incX*8), unsafe.Add(py, 4*incY*8)
	}
	for ; n != 0; n-- {
		s0 += float64(*elem(px, 0) * *elem(py, 0))
		px, py = unsafe.Add(px, incX*8), unsafe.Add(py, incY*8)
	}
	return (s0 + s1) + (s2 + s3)
}
