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

// Add is
//
//	for i, v := range s {
//		dst[i] += v
//	}
//
//go:nocheckptr
func Add(dst, s []float64) {
	n := min(len(s), len(dst))
	if n < 4 || !useAVX {
		for i, v := range s[:n] {
			dst[i] += v
		}
		return
	}
	pd, ps := ptr(dst), ptr(s)
	for ; n >= 16; n -= 16 {
		store4(pd, 0, load4(pd, 0).Add(load4(ps, 0)))
		store4(pd, 4, load4(pd, 4).Add(load4(ps, 4)))
		store4(pd, 8, load4(pd, 8).Add(load4(ps, 8)))
		store4(pd, 12, load4(pd, 12).Add(load4(ps, 12)))
		pd, ps = unsafe.Add(pd, 16*8), unsafe.Add(ps, 16*8)
	}
	if n&8 != 0 {
		store4(pd, 0, load4(pd, 0).Add(load4(ps, 0)))
		store4(pd, 4, load4(pd, 4).Add(load4(ps, 4)))
		pd, ps = unsafe.Add(pd, 8*8), unsafe.Add(ps, 8*8)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(pd, 0).Add(load4(ps, 0)))
		pd, ps = unsafe.Add(pd, 4*8), unsafe.Add(ps, 4*8)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(pd, 0).Add(load2(ps, 0)))
		pd, ps = unsafe.Add(pd, 2*8), unsafe.Add(ps, 2*8)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(pd, 0).Add(load1(ps, 0)))
	}
}

// AddConst is
//
//	for i := range x {
//		x[i] += alpha
//	}
//
//go:nocheckptr
func AddConst(alpha float64, x []float64) {
	n := len(x)
	if n < 4 || !useAVX {
		for i := range x {
			x[i] += alpha
		}
		return
	}
	a, px := archsimd.BroadcastFloat64x4(alpha), ptr(x)
	for ; n >= 16; n -= 16 {
		store4(px, 0, load4(px, 0).Add(a))
		store4(px, 4, load4(px, 4).Add(a))
		store4(px, 8, load4(px, 8).Add(a))
		store4(px, 12, load4(px, 12).Add(a))
		px = unsafe.Add(px, 16*8)
	}
	if n&8 != 0 {
		store4(px, 0, load4(px, 0).Add(a))
		store4(px, 4, load4(px, 4).Add(a))
		px = unsafe.Add(px, 8*8)
	}
	if n&4 != 0 {
		store4(px, 0, load4(px, 0).Add(a))
		px = unsafe.Add(px, 4*8)
	}
	if n&2 != 0 {
		store2(px, 0, load2(px, 0).Add(a.Lo()))
		px = unsafe.Add(px, 2*8)
	}
	if n&1 != 0 {
		store1(px, 0, load1(px, 0).Add(a.Lo()))
	}
}

// Div is
//
//	for i, v := range s {
//		dst[i] /= v
//	}
//
//go:nocheckptr
func Div(dst, s []float64) {
	n := min(len(s), len(dst))
	if n < 4 || !useAVX {
		for i, v := range s[:n] {
			dst[i] /= v
		}
		return
	}
	pd, ps := ptr(dst), ptr(s)
	for ; n >= 16; n -= 16 {
		store4(pd, 0, load4(pd, 0).Div(load4(ps, 0)))
		store4(pd, 4, load4(pd, 4).Div(load4(ps, 4)))
		store4(pd, 8, load4(pd, 8).Div(load4(ps, 8)))
		store4(pd, 12, load4(pd, 12).Div(load4(ps, 12)))
		pd, ps = unsafe.Add(pd, 16*8), unsafe.Add(ps, 16*8)
	}
	if n&8 != 0 {
		store4(pd, 0, load4(pd, 0).Div(load4(ps, 0)))
		store4(pd, 4, load4(pd, 4).Div(load4(ps, 4)))
		pd, ps = unsafe.Add(pd, 8*8), unsafe.Add(ps, 8*8)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(pd, 0).Div(load4(ps, 0)))
		pd, ps = unsafe.Add(pd, 4*8), unsafe.Add(ps, 4*8)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(pd, 0).Div(load2(ps, 0)))
		pd, ps = unsafe.Add(pd, 2*8), unsafe.Add(ps, 2*8)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(pd, 0).Div(load1(ps, 0)))
	}
}

// DivTo is
//
//	for i, v := range s {
//		dst[i] = v / t[i]
//	}
//	return dst
//
//go:nocheckptr
func DivTo(dst, s, t []float64) []float64 {
	n := min(len(s), len(t), len(dst))
	if n < 4 || !useAVX {
		for i, v := range s[:n] {
			dst[i] = v / t[i]
		}
		return dst[:n]
	}
	dst = dst[:n]
	pd, ps, pt := ptr(dst), ptr(s), ptr(t)
	for ; n >= 16; n -= 16 {
		store4(pd, 0, load4(ps, 0).Div(load4(pt, 0)))
		store4(pd, 4, load4(ps, 4).Div(load4(pt, 4)))
		store4(pd, 8, load4(ps, 8).Div(load4(pt, 8)))
		store4(pd, 12, load4(ps, 12).Div(load4(pt, 12)))
		pd, ps, pt = unsafe.Add(pd, 16*8), unsafe.Add(ps, 16*8), unsafe.Add(pt, 16*8)
	}
	if n&8 != 0 {
		store4(pd, 0, load4(ps, 0).Div(load4(pt, 0)))
		store4(pd, 4, load4(ps, 4).Div(load4(pt, 4)))
		pd, ps, pt = unsafe.Add(pd, 8*8), unsafe.Add(ps, 8*8), unsafe.Add(pt, 8*8)
	}
	if n&4 != 0 {
		store4(pd, 0, load4(ps, 0).Div(load4(pt, 0)))
		pd, ps, pt = unsafe.Add(pd, 4*8), unsafe.Add(ps, 4*8), unsafe.Add(pt, 4*8)
	}
	if n&2 != 0 {
		store2(pd, 0, load2(ps, 0).Div(load2(pt, 0)))
		pd, ps, pt = unsafe.Add(pd, 2*8), unsafe.Add(ps, 2*8), unsafe.Add(pt, 2*8)
	}
	if n&1 != 0 {
		store1(pd, 0, load1(ps, 0).Div(load1(pt, 0)))
	}
	return dst
}

// Sum is
//
//	var sum float64
//	for i := range x {
//		sum += x[i]
//	}
//
//go:nocheckptr
func Sum(x []float64) float64 {
	n := len(x)
	if n < 4 || !useAVX {
		var sum float64
		for _, v := range x {
			sum += v
		}
		return sum
	}
	px := ptr(x)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			s0 = s0.Add(load4(px, 0))
			s1 = s1.Add(load4(px, 4))
			s2 = s2.Add(load4(px, 8))
			s3 = s3.Add(load4(px, 12))
			px = unsafe.Add(px, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&8 != 0 {
		s0 = s0.Add(load4(px, 0))
		s0 = s0.Add(load4(px, 4))
		px = unsafe.Add(px, 8*8)
	}
	if n&4 != 0 {
		s0 = s0.Add(load4(px, 0))
		px = unsafe.Add(px, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		r = r.Add(load2(px, 0))
		px = unsafe.Add(px, 2*8)
	}
	if n&1 != 0 {
		r = r.Add(load1(px, 0))
	}
	return sum2(r)
}

// L1Norm is
//
//	for _, v := range x {
//		sum += math.Abs(v)
//	}
//	return sum
//
//go:nocheckptr
func L1Norm(x []float64) (sum float64) {
	n := len(x)
	if n < 4 || !useAVX {
		for _, v := range x {
			sum += math.Abs(v)
		}
		return sum
	}
	px := ptr(x)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			s0 = s0.Add(load4(px, 0).Abs())
			s1 = s1.Add(load4(px, 4).Abs())
			s2 = s2.Add(load4(px, 8).Abs())
			s3 = s3.Add(load4(px, 12).Abs())
			px = unsafe.Add(px, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&8 != 0 {
		s0 = s0.Add(load4(px, 0).Abs())
		s0 = s0.Add(load4(px, 4).Abs())
		px = unsafe.Add(px, 8*8)
	}
	if n&4 != 0 {
		s0 = s0.Add(load4(px, 0).Abs())
		px = unsafe.Add(px, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		r = r.Add(load2(px, 0).Abs())
		px = unsafe.Add(px, 2*8)
	}
	if n&1 != 0 {
		r = r.Add(load1(px, 0).Abs())
	}
	return sum2(r)
}

// L1NormInc is
//
//	for i := 0; i < n*incX; i += incX {
//		sum += math.Abs(x[i])
//	}
//	return sum
//
// If incX is zero, L1NormInc returns positive zero without accessing x.
//
//go:nocheckptr
func L1NormInc(x []float64, n, incX int) (sum float64) {
	if n <= 0 || incX <= 0 {
		return 0
	}
	if incX == 1 {
		return L1Norm(x[:n])
	}
	inc := uintptr(incX)
	checkInc(x, uintptr(n), inc, 0)
	px := unsafe.Pointer(&x[0])
	if n < 4 || !useAVX {
		for ; n != 0; n-- {
			sum += math.Abs(*elem(px, 0))
			px = unsafe.Add(px, inc*8)
		}
		return sum
	}
	var s0, s1, s2, s3 archsimd.Float64x2
	for ; n >= 8; n -= 8 {
		q := unsafe.Add(px, 4*inc*8)
		s0 = s0.Add(pair(px, q, 0).Abs())
		s1 = s1.Add(pair(px, q, inc).Abs())
		s2 = s2.Add(pair(px, q, 2*inc).Abs())
		s3 = s3.Add(pair(px, q, 3*inc).Abs())
		px = unsafe.Add(q, 4*inc*8)
	}
	for ; n >= 2; n -= 2 {
		s0 = s0.Add(pair(px, unsafe.Add(px, inc*8), 0).Abs())
		px = unsafe.Add(px, 2*inc*8)
	}
	if n != 0 {
		s1 = s1.Add(load1(px, 0).Abs())
	}
	return sum2(s0.Add(s1).Add(s2.Add(s3)))
}

// CumSum is
//
//	if len(s) == 0 {
//		return dst
//	}
//	dst[0] = s[0]
//	for i, v := range s[1:] {
//		dst[i+1] = dst[i] + v
//	}
//	return dst
//
//go:nocheckptr
func CumSum(dst, s []float64) []float64 {
	n := min(len(s), len(dst))
	if n < 4 || !useAVX {
		var sum float64
		for i, v := range s[:n] {
			sum += v
			dst[i] = sum
		}
		return dst[:n]
	}
	dst = dst[:n]
	pd, ps := ptr(dst), ptr(s)
	var sum, zero archsimd.Float64x2 // The sum so far in both elements of sum.
	for ; n >= 4; n -= 4 {
		a, b := load2(ps, 0), load2(ps, 2)
		a = a.Add(zero.InterleaveLo(a))
		b = b.Add(zero.InterleaveLo(b))
		b = b.Add(a.InterleaveHi(a))
		store2(pd, 0, sum.Add(a))
		store2(pd, 2, sum.Add(b))
		sum = sum.Add(b.InterleaveHi(b))
		pd, ps = unsafe.Add(pd, 4*8), unsafe.Add(ps, 4*8)
	}
	for ; n != 0; n-- {
		sum = sum.Add(load1(ps, 0))
		store1(pd, 0, sum)
		pd, ps = unsafe.Add(pd, 8), unsafe.Add(ps, 8)
	}
	return dst
}

// CumProd is
//
//	if len(s) == 0 {
//		return dst
//	}
//	dst[0] = s[0]
//	for i, v := range s[1:] {
//		dst[i+1] = dst[i] * v
//	}
//	return dst
//
//go:nocheckptr
func CumProd(dst, s []float64) []float64 {
	n := min(len(s), len(dst))
	if n < 4 || !useAVX {
		prod := float64(1)
		for i, v := range s[:n] {
			prod *= v
			dst[i] = prod
		}
		return dst[:n]
	}
	dst = dst[:n]
	pd, ps := ptr(dst), ptr(s)
	one := archsimd.BroadcastFloat64x4(1).Lo()
	prod := one // The product so far in both elements.
	for ; n >= 4; n -= 4 {
		a, b := load2(ps, 0), load2(ps, 2)
		a = a.Mul(one.InterleaveLo(a))
		b = b.Mul(one.InterleaveLo(b))
		b = b.Mul(a.InterleaveHi(a))
		store2(pd, 0, prod.Mul(a))
		store2(pd, 2, prod.Mul(b))
		prod = prod.Mul(b.InterleaveHi(b))
		pd, ps = unsafe.Add(pd, 4*8), unsafe.Add(ps, 4*8)
	}
	for ; n != 0; n-- {
		prod = prod.Mul(load1(ps, 0))
		store1(pd, 0, prod)
		pd, ps = unsafe.Add(pd, 8), unsafe.Add(ps, 8)
	}
	return dst
}

// L1Dist is
//
//	var norm float64
//	for i, v := range s {
//		norm += math.Abs(t[i] - v)
//	}
//	return norm
//
//go:nocheckptr
func L1Dist(s, t []float64) float64 {
	n := min(len(s), len(t))
	if n < 4 || !useAVX {
		var norm float64
		for i, v := range s[:n] {
			norm += math.Abs(t[i] - v)
		}
		return norm
	}
	ps, pt := ptr(s), ptr(t)
	var s0 archsimd.Float64x4
	if n >= 16 {
		var s1, s2, s3 archsimd.Float64x4
		for ; n >= 16; n -= 16 {
			s0 = s0.Add(load4(pt, 0).Sub(load4(ps, 0)).Abs())
			s1 = s1.Add(load4(pt, 4).Sub(load4(ps, 4)).Abs())
			s2 = s2.Add(load4(pt, 8).Sub(load4(ps, 8)).Abs())
			s3 = s3.Add(load4(pt, 12).Sub(load4(ps, 12)).Abs())
			ps, pt = unsafe.Add(ps, 16*8), unsafe.Add(pt, 16*8)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&8 != 0 {
		s0 = s0.Add(load4(pt, 0).Sub(load4(ps, 0)).Abs())
		s0 = s0.Add(load4(pt, 4).Sub(load4(ps, 4)).Abs())
		ps, pt = unsafe.Add(ps, 8*8), unsafe.Add(pt, 8*8)
	}
	if n&4 != 0 {
		s0 = s0.Add(load4(pt, 0).Sub(load4(ps, 0)).Abs())
		ps, pt = unsafe.Add(ps, 4*8), unsafe.Add(pt, 4*8)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&2 != 0 {
		r = r.Add(load2(pt, 0).Sub(load2(ps, 0)).Abs())
		ps, pt = unsafe.Add(ps, 2*8), unsafe.Add(pt, 2*8)
	}
	if n&1 != 0 {
		r = r.Add(load1(pt, 0).Sub(load1(ps, 0)).Abs())
	}
	return sum2(r)
}

// LinfDist is
//
//	var norm float64
//	if len(s) == 0 {
//		return 0
//	}
//	norm = math.Abs(t[0] - s[0])
//	for i, v := range s[1:] {
//		absDiff := math.Abs(t[i+1] - v)
//		if absDiff > norm || math.IsNaN(norm) {
//			norm = absDiff
//		}
//	}
//	return norm
//
//go:nocheckptr
func LinfDist(s, t []float64) float64 {
	n := min(len(s), len(t))
	if n < 4 || !useAVX {
		if n == 0 {
			return 0
		}
		norm := math.Abs(t[0] - s[0])
		for i, v := range s[1:n] {
			absDiff := math.Abs(t[i+1] - v)
			if absDiff > norm || math.IsNaN(norm) {
				norm = absDiff
			}
		}
		return norm
	}
	ps, pt := ptr(s), ptr(t)
	// Max returns its argument if the receiver is NaN. The result stays negative if
	// every difference is NaN.
	s0 := archsimd.BroadcastFloat64x4(-1)
	if n >= 16 {
		s1, s2, s3 := s0, s0, s0
		for ; n >= 16; n -= 16 {
			s0 = load4(pt, 0).Sub(load4(ps, 0)).Abs().Max(s0)
			s1 = load4(pt, 4).Sub(load4(ps, 4)).Abs().Max(s1)
			s2 = load4(pt, 8).Sub(load4(ps, 8)).Abs().Max(s2)
			s3 = load4(pt, 12).Sub(load4(ps, 12)).Abs().Max(s3)
			ps, pt = unsafe.Add(ps, 16*8), unsafe.Add(pt, 16*8)
		}
		s0 = s0.Max(s1).Max(s2.Max(s3))
	}
	if n&8 != 0 {
		s0 = load4(pt, 0).Sub(load4(ps, 0)).Abs().Max(s0)
		s0 = load4(pt, 4).Sub(load4(ps, 4)).Abs().Max(s0)
		ps, pt = unsafe.Add(ps, 8*8), unsafe.Add(pt, 8*8)
	}
	if n&4 != 0 {
		s0 = load4(pt, 0).Sub(load4(ps, 0)).Abs().Max(s0)
		ps, pt = unsafe.Add(ps, 4*8), unsafe.Add(pt, 4*8)
	}
	r := s0.Lo().Max(s0.Hi())
	if n&2 != 0 {
		r = load2(pt, 0).Sub(load2(ps, 0)).Abs().Max(r)
		ps, pt = unsafe.Add(ps, 2*8), unsafe.Add(pt, 2*8)
	}
	if n&1 != 0 {
		// Both elements hold the last one, because a zero would hide a NaN.
		d := load1(pt, 0).Sub(load1(ps, 0)).Abs()
		r = d.InterleaveLo(d).Max(r)
	}
	r = r.Max(r.HiToLo())
	if int64(r.ToBits().Elem(0)) < 0 {
		return math.NaN()
	}
	return r.Elem(0)
}
