// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f64

import (
	"math"
	"simd/archsimd"
	"unsafe"
)

// The square of a value below minSquare can lose accuracy to underflow. A sum of
// squares above it cannot have lost more than a rounding error.
const minSquare = 0x1p-900

// L2NormUnitary returns the L2-norm of x.
func L2NormUnitary(x []float64) (norm float64) {
	n := len(x)
	if n == 0 {
		return 0
	}
	if useAVX {
		if sum := sumSquares(x); sum >= minSquare && sum <= math.MaxFloat64 {
			return math.Sqrt(sum)
		}
	}
	return l2NormUnitaryScalar(x)
}

//go:nocheckptr
func sumSquares(x []float64) float64 {
	n := len(x)
	px := ptr(x)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			v0, v1, v2, v3 := load4(px, 0), load4(px, 4), load4(px, 8), load4(px, 12)
			s0 = v0.MulAdd(v0, s0)
			s1 = v1.MulAdd(v1, s1)
			s2 = v2.MulAdd(v2, s2)
			s3 = v3.MulAdd(v3, s3)
			px = unsafe.Add(px, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	for ; n >= 4; n -= 4 {
		v := load4(px, 0)
		s0 = v.MulAdd(v, s0)
		px = unsafe.Add(px, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		v := load2(px, 0)
		r = v.MulAdd(v, r)
		px = unsafe.Add(px, 2*8)
	}
	if n&1 != 0 {
		v := load1(px, 0)
		r = v.MulAdd(v, r)
	}
	return sum2(r)
}

// L2NormInc returns the L2-norm of x.
//
//go:nocheckptr
func L2NormInc(x []float64, n, incX uintptr) (norm float64) {
	if n == 0 || incX == 0 {
		return 0
	}
	if incX == 1 {
		return L2NormUnitary(x[:n])
	}
	checkInc(x, n, incX, 0)
	px := unsafe.Pointer(&x[0])
	var s0, s1, s2, s3 float64
	i := n
	for ; i >= 4; i -= 4 {
		v0, v1, v2, v3 := *elem(px, 0), *elem(px, incX), *elem(px, 2*incX), *elem(px, 3*incX)
		s0 += float64(v0 * v0)
		s1 += float64(v1 * v1)
		s2 += float64(v2 * v2)
		s3 += float64(v3 * v3)
		px = unsafe.Add(px, 4*incX*8)
	}
	for ; i != 0; i-- {
		v := *elem(px, 0)
		s0 += float64(v * v)
		px = unsafe.Add(px, incX*8)
	}
	if sum := (s0 + s1) + (s2 + s3); sum >= minSquare && sum <= math.MaxFloat64 {
		return math.Sqrt(sum)
	}
	return l2NormIncScalar(x, n, incX)
}

// L2DistanceUnitary returns the L2-norm of x-y.
func L2DistanceUnitary(x, y []float64) (norm float64) {
	n := min(len(x), len(y))
	if n == 0 {
		return 0
	}
	if useAVX {
		if sum := sumSquaredDiffs(x[:n], y[:n]); sum >= minSquare && sum <= math.MaxFloat64 {
			return math.Sqrt(sum)
		}
	}
	return l2DistanceUnitaryScalar(x[:n], y[:n])
}

//go:nocheckptr
func sumSquaredDiffs(x, y []float64) float64 {
	n := len(x)
	px, py := ptr(x), ptr(y)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			v0, v1, v2, v3 := load4(px, 0).Sub(load4(py, 0)), load4(px, 4).Sub(load4(py, 4)), load4(px, 8).Sub(load4(py, 8)), load4(px, 12).Sub(load4(py, 12))
			s0 = v0.MulAdd(v0, s0)
			s1 = v1.MulAdd(v1, s1)
			s2 = v2.MulAdd(v2, s2)
			s3 = v3.MulAdd(v3, s3)
			px, py = unsafe.Add(px, 16*8), unsafe.Add(py, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	for ; n >= 4; n -= 4 {
		v := load4(px, 0).Sub(load4(py, 0))
		s0 = v.MulAdd(v, s0)
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		v := load2(px, 0).Sub(load2(py, 0))
		r = v.MulAdd(v, r)
		px, py = unsafe.Add(px, 2*8), unsafe.Add(py, 2*8)
	}
	if n&1 != 0 {
		v := load1(px, 0).Sub(load1(py, 0))
		r = v.MulAdd(v, r)
	}
	return sum2(r)
}
