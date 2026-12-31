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

// Ger, GemvN and GemvT copy a strided vector into a contiguous buffer, gebuf
// elements at a time. Clearing the buffer takes time, so vectors with up to
// geshort elements use a smaller one.
const (
	gebuf   = 128
	geshort = 32
)

// geIndex returns the index of the first element of a vector with n elements.
func geIndex(n, inc uintptr) uintptr {
	if int(inc) < 0 {
		return -(n - 1) * inc
	}
	return 0
}

// pack copies n elements of x to the contiguous dst. It writes vectors, because
// a vector load is slow after separate stores to its elements.
//
//go:nocheckptr
func pack(dst, x unsafe.Pointer, n, incX uintptr) {
	for ; n >= 4; n -= 4 {
		x2 := unsafe.Add(x, 2*incX*8)
		lo, hi := pair(x, unsafe.Add(x, incX*8), 0), pair(x2, unsafe.Add(x2, incX*8), 0)
		store4(dst, 0, lo.Enlarge().SetHi(hi))
		dst, x = unsafe.Add(dst, 4*8), unsafe.Add(x, 4*incX*8)
	}
	if n&2 != 0 {
		store2(dst, 0, pair(x, unsafe.Add(x, incX*8), 0))
		dst, x = unsafe.Add(dst, 2*8), unsafe.Add(x, 2*incX*8)
	}
	if n&1 != 0 {
		store1(dst, 0, load1(x, 0))
	}
}

// unpack copies n elements of the contiguous x to dst.
//
//go:nocheckptr
func unpack(dst, x unsafe.Pointer, n, incDst uintptr) {
	for i := uintptr(0); i < n; i++ {
		*elem(dst, 0) = *elem(x, i)
		dst = unsafe.Add(dst, incDst*8)
	}
}

// Ger performs the rank-one operation
//
//	A += alpha * x * yᵀ
//
// where A is an m×n dense matrix, x and y are vectors, and alpha is a scalar.
//
//go:nocheckptr
func Ger(m, n uintptr, alpha float64, x []float64, incX uintptr, y []float64, incY uintptr, a []float64, lda uintptr) {
	if m == 0 || n == 0 || len(x) == 0 || len(y) == 0 {
		return
	}
	kx, ky := geIndex(m, incX), geIndex(n, incY)
	checkInc(x, m, incX, kx)
	checkInc(y, n, incY, ky)
	_ = a[(m-1)*lda+n-1]
	px, py, pa := unsafe.Pointer(&x[kx]), unsafe.Pointer(&y[ky]), ptr(a)
	if !useAVX {
		for ; m != 0; m-- {
			t := alpha * *elem(px, 0)
			for j := uintptr(0); j < n; j++ {
				*elem(pa, j) += float64(t * *elem(py, j*incY))
			}
			px, pa = unsafe.Add(px, incX*8), unsafe.Add(pa, lda*8)
		}
		return
	}
	if incY == 1 {
		gerRows(int(m), int(n), alpha, px, incX, py, pa, lda)
		return
	}
	if n <= geshort {
		var buf [geshort]float64
		p := unsafe.Pointer(&buf)
		pack(p, py, n, incY)
		gerRows(int(m), int(n), alpha, px, incX, p, pa, lda)
		return
	}
	gerPacked(m, n, alpha, px, incX, py, incY, pa, lda)
}

// gerPacked is gerRows for a strided y.
func gerPacked(m, n uintptr, alpha float64, px unsafe.Pointer, incX uintptr, py unsafe.Pointer, incY uintptr, pa unsafe.Pointer, lda uintptr) {
	var buf [gebuf]float64
	for j := uintptr(0); j < n; j += gebuf {
		nb := min(n-j, gebuf)
		pack(unsafe.Pointer(&buf), unsafe.Add(py, j*incY*8), nb, incY)
		gerRows(int(m), int(nb), alpha, px, incX, unsafe.Pointer(&buf), unsafe.Add(pa, j*8), lda)
	}
}

//go:nocheckptr
func gerRows(m, n int, alpha float64, x unsafe.Pointer, incX uintptr, y, a unsafe.Pointer, lda uintptr) {
	va := archsimd.BroadcastFloat64x4(alpha)
	for ; m >= 4; m -= 4 {
		q, p0, p1 := y, a, unsafe.Add(a, lda*8)
		p2, p3 := unsafe.Add(a, 2*lda*8), unsafe.Add(a, 3*lda*8)
		t0 := splat(x, 0).Mul(va)
		t1 := splat(x, incX).Mul(va)
		t2 := splat(x, 2*incX).Mul(va)
		t3 := splat(x, 3*incX).Mul(va)
		for j := n; j >= 8; j -= 8 {
			u, v := load4(q, 0), load4(q, 4)
			store4(p0, 0, u.Mul(t0).Add(load4(p0, 0)))
			store4(p0, 4, v.Mul(t0).Add(load4(p0, 4)))
			store4(p1, 0, u.Mul(t1).Add(load4(p1, 0)))
			store4(p1, 4, v.Mul(t1).Add(load4(p1, 4)))
			store4(p2, 0, u.Mul(t2).Add(load4(p2, 0)))
			store4(p2, 4, v.Mul(t2).Add(load4(p2, 4)))
			store4(p3, 0, u.Mul(t3).Add(load4(p3, 0)))
			store4(p3, 4, v.Mul(t3).Add(load4(p3, 4)))
			p0, p1 = unsafe.Add(p0, 8*8), unsafe.Add(p1, 8*8)
			p2, p3 = unsafe.Add(p2, 8*8), unsafe.Add(p3, 8*8)
			q = unsafe.Add(q, 8*8)
		}
		if n&4 != 0 {
			u := load4(q, 0)
			store4(p0, 0, u.Mul(t0).Add(load4(p0, 0)))
			store4(p1, 0, u.Mul(t1).Add(load4(p1, 0)))
			store4(p2, 0, u.Mul(t2).Add(load4(p2, 0)))
			store4(p3, 0, u.Mul(t3).Add(load4(p3, 0)))
			p0, p1 = unsafe.Add(p0, 4*8), unsafe.Add(p1, 4*8)
			p2, p3 = unsafe.Add(p2, 4*8), unsafe.Add(p3, 4*8)
			q = unsafe.Add(q, 4*8)
		}
		if n&2 != 0 {
			u := load2(q, 0)
			store2(p0, 0, u.Mul(t0.Lo()).Add(load2(p0, 0)))
			store2(p1, 0, u.Mul(t1.Lo()).Add(load2(p1, 0)))
			store2(p2, 0, u.Mul(t2.Lo()).Add(load2(p2, 0)))
			store2(p3, 0, u.Mul(t3.Lo()).Add(load2(p3, 0)))
			p0, p1 = unsafe.Add(p0, 2*8), unsafe.Add(p1, 2*8)
			p2, p3 = unsafe.Add(p2, 2*8), unsafe.Add(p3, 2*8)
			q = unsafe.Add(q, 2*8)
		}
		if n&1 != 0 {
			u := load1(q, 0)
			store1(p0, 0, u.Mul(t0.Lo()).Add(load1(p0, 0)))
			store1(p1, 0, u.Mul(t1.Lo()).Add(load1(p1, 0)))
			store1(p2, 0, u.Mul(t2.Lo()).Add(load1(p2, 0)))
			store1(p3, 0, u.Mul(t3.Lo()).Add(load1(p3, 0)))
		}
		x, a = unsafe.Add(x, 4*incX*8), unsafe.Add(a, 4*lda*8)
	}
	for ; m > 0; m-- {
		t := splat(x, 0).Mul(va)
		q, p := y, a
		for j := n; j >= 4; j -= 4 {
			store4(p, 0, load4(q, 0).Mul(t).Add(load4(p, 0)))
			q, p = unsafe.Add(q, 4*8), unsafe.Add(p, 4*8)
		}
		if n&2 != 0 {
			store2(p, 0, load2(q, 0).Mul(t.Lo()).Add(load2(p, 0)))
			q, p = unsafe.Add(q, 2*8), unsafe.Add(p, 2*8)
		}
		if n&1 != 0 {
			store1(p, 0, load1(q, 0).Mul(t.Lo()).Add(load1(p, 0)))
		}
		x, a = unsafe.Add(x, incX*8), unsafe.Add(a, lda*8)
	}
}

// GemvN computes
//
//	y = alpha * A * x + beta * y
//
// where A is an m×n dense matrix, x and y are vectors, and alpha and beta are scalars.
//
//go:nocheckptr
func GemvN(m, n uintptr, alpha float64, a []float64, lda uintptr, x []float64, incX uintptr, beta float64, y []float64, incY uintptr) {
	if m == 0 || n == 0 {
		return
	}
	kx, ky := geIndex(n, incX), geIndex(m, incY)
	checkInc(x, n, incX, kx)
	checkInc(y, m, incY, ky)
	_ = a[(m-1)*lda+n-1]
	px, py, pa := unsafe.Pointer(&x[kx]), unsafe.Pointer(&y[ky]), ptr(a)
	if !useAVX {
		for ; m != 0; m-- {
			var sum float64
			for j := uintptr(0); j < n; j++ {
				sum += float64(*elem(pa, j) * *elem(px, j*incX))
			}
			if beta == 0 {
				*elem(py, 0) = alpha * sum
			} else {
				*elem(py, 0) = float64(beta**elem(py, 0)) + float64(alpha*sum)
			}
			py, pa = unsafe.Add(py, incY*8), unsafe.Add(pa, lda*8)
		}
		return
	}
	if incX == 1 {
		if n < 8 {
			gemvNShortRows(int(m), int(n), alpha, pa, lda, px, beta, py, incY)
			return
		}
		gemvNRows(int(m), int(n), alpha, pa, lda, px, beta, py, incY)
		return
	}
	if n <= geshort {
		var buf [geshort]float64
		p := unsafe.Pointer(&buf)
		pack(p, px, n, incX)
		if n < 8 {
			gemvNShortRows(int(m), int(n), alpha, pa, lda, p, beta, py, incY)
			return
		}
		gemvNRows(int(m), int(n), alpha, pa, lda, p, beta, py, incY)
		return
	}
	gemvNPacked(m, n, alpha, pa, lda, px, incX, beta, py, incY)
}

// gemvNPacked is gemvNRows for a strided x.
func gemvNPacked(m, n uintptr, alpha float64, pa unsafe.Pointer, lda uintptr, px unsafe.Pointer, incX uintptr, beta float64, py unsafe.Pointer, incY uintptr) {
	var buf [gebuf]float64
	for j := uintptr(0); j < n; j += gebuf {
		nb := min(n-j, gebuf)
		pack(unsafe.Pointer(&buf), unsafe.Add(px, j*incX*8), nb, incX)
		gemvNRows(int(m), int(nb), alpha, unsafe.Add(pa, j*8), lda, unsafe.Pointer(&buf), beta, py, incY)
		beta = 1
	}
}

// gemvNRows is GemvN for a contiguous x. It reads each element of x once for
// four rows of A.
//
//go:nocheckptr
func gemvNRows(m, n int, alpha float64, a unsafe.Pointer, lda uintptr, x unsafe.Pointer, beta float64, y unsafe.Pointer, incY uintptr) {
	keep := math.Float64bits(beta) << 1 // Zero if beta is zero.
	va, vb := archsimd.BroadcastFloat64x2(alpha), archsimd.BroadcastFloat64x2(beta)
	for ; m >= 4; m -= 4 {
		q, a0, a1 := x, a, unsafe.Add(a, lda*8)
		a2, a3 := unsafe.Add(a, 2*lda*8), unsafe.Add(a, 3*lda*8)
		var s0, s1, s2, s3 archsimd.Float64x4
		if n >= 16 {
			var t0, t1, t2, t3 archsimd.Float64x4
			for j := n; j >= 16; j -= 16 {
				u := load4(q, 0)
				s0 = load4(a0, 0).MulAdd(u, s0)
				s1 = load4(a1, 0).MulAdd(u, s1)
				s2 = load4(a2, 0).MulAdd(u, s2)
				s3 = load4(a3, 0).MulAdd(u, s3)
				u = load4(q, 4)
				t0 = load4(a0, 4).MulAdd(u, t0)
				t1 = load4(a1, 4).MulAdd(u, t1)
				t2 = load4(a2, 4).MulAdd(u, t2)
				t3 = load4(a3, 4).MulAdd(u, t3)
				u = load4(q, 8)
				s0 = load4(a0, 8).MulAdd(u, s0)
				s1 = load4(a1, 8).MulAdd(u, s1)
				s2 = load4(a2, 8).MulAdd(u, s2)
				s3 = load4(a3, 8).MulAdd(u, s3)
				u = load4(q, 12)
				t0 = load4(a0, 12).MulAdd(u, t0)
				t1 = load4(a1, 12).MulAdd(u, t1)
				t2 = load4(a2, 12).MulAdd(u, t2)
				t3 = load4(a3, 12).MulAdd(u, t3)
				a0, a1 = unsafe.Add(a0, 16*8), unsafe.Add(a1, 16*8)
				a2, a3 = unsafe.Add(a2, 16*8), unsafe.Add(a3, 16*8)
				q = unsafe.Add(q, 16*8)
			}
			s0, s1, s2, s3 = s0.Add(t0), s1.Add(t1), s2.Add(t2), s3.Add(t3)
		}
		if n&8 != 0 {
			u, v := load4(q, 0), load4(q, 4)
			s0 = load4(a0, 0).MulAdd(u, s0)
			s1 = load4(a1, 0).MulAdd(u, s1)
			s2 = load4(a2, 0).MulAdd(u, s2)
			s3 = load4(a3, 0).MulAdd(u, s3)
			s0 = load4(a0, 4).MulAdd(v, s0)
			s1 = load4(a1, 4).MulAdd(v, s1)
			s2 = load4(a2, 4).MulAdd(v, s2)
			s3 = load4(a3, 4).MulAdd(v, s3)
			a0, a1 = unsafe.Add(a0, 8*8), unsafe.Add(a1, 8*8)
			a2, a3 = unsafe.Add(a2, 8*8), unsafe.Add(a3, 8*8)
			q = unsafe.Add(q, 8*8)
		}
		if n&4 != 0 {
			u := load4(q, 0)
			s0 = load4(a0, 0).MulAdd(u, s0)
			s1 = load4(a1, 0).MulAdd(u, s1)
			s2 = load4(a2, 0).MulAdd(u, s2)
			s3 = load4(a3, 0).MulAdd(u, s3)
			a0, a1 = unsafe.Add(a0, 4*8), unsafe.Add(a1, 4*8)
			a2, a3 = unsafe.Add(a2, 4*8), unsafe.Add(a3, 4*8)
			q = unsafe.Add(q, 4*8)
		}
		s0, s2 = s0.ConcatAddPairsGrouped(s1), s2.ConcatAddPairsGrouped(s3)
		lo, hi := s0.Lo().Add(s0.Hi()), s2.Lo().Add(s2.Hi())
		if n&2 != 0 {
			u := load2(q, 0)
			b0, b1, b2, b3 := load2(a0, 0), load2(a1, 0), load2(a2, 0), load2(a3, 0)
			u0, u1 := u.InterleaveLo(u), u.InterleaveHi(u)
			lo = b0.InterleaveLo(b1).MulAdd(u0, lo)
			hi = b2.InterleaveLo(b3).MulAdd(u0, hi)
			lo = b0.InterleaveHi(b1).MulAdd(u1, lo)
			hi = b2.InterleaveHi(b3).MulAdd(u1, hi)
			a0, a1 = unsafe.Add(a0, 2*8), unsafe.Add(a1, 2*8)
			a2, a3 = unsafe.Add(a2, 2*8), unsafe.Add(a3, 2*8)
			q = unsafe.Add(q, 2*8)
		}
		if n&1 != 0 {
			u := pair(q, q, 0)
			lo = pair(a0, a1, 0).MulAdd(u, lo)
			hi = pair(a2, a3, 0).MulAdd(u, hi)
		}
		lo, hi = lo.Mul(va), hi.Mul(va)
		y1, y2, y3 := unsafe.Add(y, incY*8), unsafe.Add(y, 2*incY*8), unsafe.Add(y, 3*incY*8)
		if incY == 1 {
			if keep != 0 {
				lo = load2(y, 0).Mul(vb).Add(lo)
				hi = load2(y, 2).Mul(vb).Add(hi)
			}
			store2(y, 0, lo)
			store2(y, 2, hi)
		} else {
			if keep != 0 {
				lo = pair(y, y1, 0).Mul(vb).Add(lo)
				hi = pair(y2, y3, 0).Mul(vb).Add(hi)
			}
			store1(y, 0, lo)
			store1(y1, 0, lo.InterleaveHi(lo))
			store1(y2, 0, hi)
			store1(y3, 0, hi.InterleaveHi(hi))
		}
		y, a = unsafe.Add(y, 4*incY*8), unsafe.Add(a, 4*lda*8)
	}
	for ; m > 0; m-- {
		q, p := x, a
		var s0, s1 archsimd.Float64x4
		for j := n; j >= 8; j -= 8 {
			s0 = load4(p, 0).MulAdd(load4(q, 0), s0)
			s1 = load4(p, 4).MulAdd(load4(q, 4), s1)
			q, p = unsafe.Add(q, 8*8), unsafe.Add(p, 8*8)
		}
		s0 = s0.Add(s1)
		if n&4 != 0 {
			s0 = load4(p, 0).MulAdd(load4(q, 0), s0)
			q, p = unsafe.Add(q, 4*8), unsafe.Add(p, 4*8)
		}
		r := s0.Lo().Add(s0.Hi())
		if n&2 != 0 {
			r = load2(p, 0).MulAdd(load2(q, 0), r)
			q, p = unsafe.Add(q, 2*8), unsafe.Add(p, 2*8)
		}
		if n&1 != 0 {
			r = load1(p, 0).MulAdd(load1(q, 0), r)
		}
		r = r.ConcatAddPairs(r).Mul(va)
		if keep != 0 {
			r = load1(y, 0).Mul(vb).Add(r)
		}
		store1(y, 0, r)
		y, a = unsafe.Add(y, incY*8), unsafe.Add(a, lda*8)
	}
}

// GemvT computes
//
//	y = alpha * Aᵀ * x + beta * y
//
// where A is an m×n dense matrix, x and y are vectors, and alpha and beta are scalars.
//
//go:nocheckptr
func GemvT(m, n uintptr, alpha float64, a []float64, lda uintptr, x []float64, incX uintptr, beta float64, y []float64, incY uintptr) {
	if m == 0 || n == 0 {
		return
	}
	kx, ky := geIndex(m, incX), geIndex(n, incY)
	checkInc(x, m, incX, kx)
	checkInc(y, n, incY, ky)
	_ = a[(m-1)*lda+n-1]
	px, py, pa := unsafe.Pointer(&x[kx]), unsafe.Pointer(&y[ky]), ptr(a)
	if !useAVX {
		scaleInc(beta, py, n, incY)
		for ; m != 0; m-- {
			t := alpha * *elem(px, 0)
			for j := uintptr(0); j < n; j++ {
				*elem(py, j*incY) += float64(t * *elem(pa, j))
			}
			px, pa = unsafe.Add(px, incX*8), unsafe.Add(pa, lda*8)
		}
		return
	}
	if incY == 1 {
		if beta == 0 {
			clear(y[:n])
		} else if beta != 1 {
			ScalUnitary(beta, y[:n])
		}
		gemvTRows(int(m), int(n), alpha, pa, lda, px, incX, py)
		return
	}
	if n <= geshort {
		var buf [geshort]float64
		p := unsafe.Pointer(&buf)
		if beta != 0 {
			pack(p, py, n, incY)
			if beta != 1 {
				ScalUnitary(beta, buf[:n])
			}
		}
		gemvTRows(int(m), int(n), alpha, pa, lda, px, incX, p)
		unpack(py, p, n, incY)
		return
	}
	gemvTPacked(m, n, alpha, pa, lda, px, incX, beta, py, incY)
}

// gemvTPacked scales a strided y by beta and adds alpha * Aᵀ * x to it.
func gemvTPacked(m, n uintptr, alpha float64, pa unsafe.Pointer, lda uintptr, px unsafe.Pointer, incX uintptr, beta float64, py unsafe.Pointer, incY uintptr) {
	var buf [gebuf]float64
	for j := uintptr(0); j < n; j += gebuf {
		nb := min(n-j, gebuf)
		p := unsafe.Add(py, j*incY*8)
		scaleInc(beta, p, nb, incY)
		pack(unsafe.Pointer(&buf), p, nb, incY)
		gemvTRows(int(m), int(nb), alpha, unsafe.Add(pa, j*8), lda, px, incX, unsafe.Pointer(&buf))
		unpack(p, unsafe.Pointer(&buf), nb, incY)
	}
}

// scaleInc multiplies n elements of x by beta. If beta is zero it does not read
// them.
func scaleInc(beta float64, x unsafe.Pointer, n, incX uintptr) {
	if beta == 1 {
		return
	}
	for i := uintptr(0); i < n; i++ {
		if beta == 0 {
			*elem(x, i*incX) = 0
		} else {
			*elem(x, i*incX) *= beta
		}
	}
}

// gemvTRows adds alpha * Aᵀ * x to the contiguous y. It updates y once for four
// rows of A.
// The products are added up before y, because y depends on the previous rows.
//
//go:nocheckptr
func gemvTRows(m, n int, alpha float64, a unsafe.Pointer, lda uintptr, x unsafe.Pointer, incX uintptr, y unsafe.Pointer) {
	va := archsimd.BroadcastFloat64x4(alpha)
	for ; m >= 4; m -= 4 {
		q, a0, a1 := y, a, unsafe.Add(a, lda*8)
		a2, a3 := unsafe.Add(a, 2*lda*8), unsafe.Add(a, 3*lda*8)
		x0 := splat(x, 0).Mul(va)
		x1 := splat(x, incX).Mul(va)
		x2 := splat(x, 2*incX).Mul(va)
		x3 := splat(x, 3*incX).Mul(va)
		for j := n; j >= 8; j -= 8 {
			u, v := load4(a0, 0).Mul(x0), load4(a0, 4).Mul(x0)
			u = load4(a1, 0).MulAdd(x1, u)
			v = load4(a1, 4).MulAdd(x1, v)
			u = load4(a2, 0).MulAdd(x2, u)
			v = load4(a2, 4).MulAdd(x2, v)
			u = load4(a3, 0).MulAdd(x3, u)
			v = load4(a3, 4).MulAdd(x3, v)
			store4(q, 0, load4(q, 0).Add(u))
			store4(q, 4, load4(q, 4).Add(v))
			a0, a1 = unsafe.Add(a0, 8*8), unsafe.Add(a1, 8*8)
			a2, a3 = unsafe.Add(a2, 8*8), unsafe.Add(a3, 8*8)
			q = unsafe.Add(q, 8*8)
		}
		if n&4 != 0 {
			u := load4(a0, 0).Mul(x0)
			u = load4(a1, 0).MulAdd(x1, u)
			u = load4(a2, 0).MulAdd(x2, u)
			u = load4(a3, 0).MulAdd(x3, u)
			store4(q, 0, load4(q, 0).Add(u))
			a0, a1 = unsafe.Add(a0, 4*8), unsafe.Add(a1, 4*8)
			a2, a3 = unsafe.Add(a2, 4*8), unsafe.Add(a3, 4*8)
			q = unsafe.Add(q, 4*8)
		}
		if n&2 != 0 {
			u := load2(a0, 0).Mul(x0.Lo())
			u = load2(a1, 0).MulAdd(x1.Lo(), u)
			u = load2(a2, 0).MulAdd(x2.Lo(), u)
			u = load2(a3, 0).MulAdd(x3.Lo(), u)
			store2(q, 0, load2(q, 0).Add(u))
			a0, a1 = unsafe.Add(a0, 2*8), unsafe.Add(a1, 2*8)
			a2, a3 = unsafe.Add(a2, 2*8), unsafe.Add(a3, 2*8)
			q = unsafe.Add(q, 2*8)
		}
		if n&1 != 0 {
			u := load1(a0, 0).Mul(x0.Lo())
			u = load1(a1, 0).MulAdd(x1.Lo(), u)
			u = load1(a2, 0).MulAdd(x2.Lo(), u)
			u = load1(a3, 0).MulAdd(x3.Lo(), u)
			store1(q, 0, load1(q, 0).Add(u))
		}
		x, a = unsafe.Add(x, 4*incX*8), unsafe.Add(a, 4*lda*8)
	}
	for ; m > 0; m-- {
		x0 := splat(x, 0).Mul(va)
		q, p := y, a
		for j := n; j >= 4; j -= 4 {
			store4(q, 0, load4(p, 0).MulAdd(x0, load4(q, 0)))
			q, p = unsafe.Add(q, 4*8), unsafe.Add(p, 4*8)
		}
		if n&2 != 0 {
			store2(q, 0, load2(p, 0).MulAdd(x0.Lo(), load2(q, 0)))
			q, p = unsafe.Add(q, 2*8), unsafe.Add(p, 2*8)
		}
		if n&1 != 0 {
			store1(q, 0, load1(p, 0).MulAdd(x0.Lo(), load1(q, 0)))
		}
		x, a = unsafe.Add(x, incX*8), unsafe.Add(a, lda*8)
	}
}

// gemvNShortRows is gemvNRows for n < 8. The sums of short rows take less time
// in vectors of two elements.
//
//go:nocheckptr
func gemvNShortRows(m, n int, alpha float64, a unsafe.Pointer, lda uintptr, x unsafe.Pointer, beta float64, y unsafe.Pointer, incY uintptr) {
	keep := math.Float64bits(beta) << 1 // Zero if beta is zero.
	va, vb := archsimd.BroadcastFloat64x2(alpha), archsimd.BroadcastFloat64x2(beta)
	for ; m >= 4; m -= 4 {
		q, a0, a1 := x, a, unsafe.Add(a, lda*8)
		a2, a3 := unsafe.Add(a, 2*lda*8), unsafe.Add(a, 3*lda*8)
		var s0, s1, s2, s3 archsimd.Float64x2
		if n&4 != 0 {
			u, v := load2(q, 0), load2(q, 2)
			s0 = load2(a0, 0).Mul(u)
			s1 = load2(a1, 0).Mul(u)
			s2 = load2(a2, 0).Mul(u)
			s3 = load2(a3, 0).Mul(u)
			s0 = load2(a0, 2).MulAdd(v, s0)
			s1 = load2(a1, 2).MulAdd(v, s1)
			s2 = load2(a2, 2).MulAdd(v, s2)
			s3 = load2(a3, 2).MulAdd(v, s3)
			a0, a1 = unsafe.Add(a0, 4*8), unsafe.Add(a1, 4*8)
			a2, a3 = unsafe.Add(a2, 4*8), unsafe.Add(a3, 4*8)
			q = unsafe.Add(q, 4*8)
		}
		if n&2 != 0 {
			u := load2(q, 0)
			s0 = load2(a0, 0).MulAdd(u, s0)
			s1 = load2(a1, 0).MulAdd(u, s1)
			s2 = load2(a2, 0).MulAdd(u, s2)
			s3 = load2(a3, 0).MulAdd(u, s3)
			a0, a1 = unsafe.Add(a0, 2*8), unsafe.Add(a1, 2*8)
			a2, a3 = unsafe.Add(a2, 2*8), unsafe.Add(a3, 2*8)
			q = unsafe.Add(q, 2*8)
		}
		lo, hi := s0.ConcatAddPairs(s1), s2.ConcatAddPairs(s3)
		if n&1 != 0 {
			u := pair(q, q, 0)
			lo = pair(a0, a1, 0).MulAdd(u, lo)
			hi = pair(a2, a3, 0).MulAdd(u, hi)
		}
		lo, hi = lo.Mul(va), hi.Mul(va)
		y1, y2, y3 := unsafe.Add(y, incY*8), unsafe.Add(y, 2*incY*8), unsafe.Add(y, 3*incY*8)
		if incY == 1 {
			if keep != 0 {
				lo = load2(y, 0).Mul(vb).Add(lo)
				hi = load2(y, 2).Mul(vb).Add(hi)
			}
			store2(y, 0, lo)
			store2(y, 2, hi)
		} else {
			if keep != 0 {
				lo = pair(y, y1, 0).Mul(vb).Add(lo)
				hi = pair(y2, y3, 0).Mul(vb).Add(hi)
			}
			store1(y, 0, lo)
			store1(y1, 0, lo.InterleaveHi(lo))
			store1(y2, 0, hi)
			store1(y3, 0, hi.InterleaveHi(hi))
		}
		y, a = unsafe.Add(y, 4*incY*8), unsafe.Add(a, 4*lda*8)
	}
	for ; m > 0; m-- {
		q, p := x, a
		var r archsimd.Float64x2
		for j := n; j >= 2; j -= 2 {
			r = load2(p, 0).MulAdd(load2(q, 0), r)
			q, p = unsafe.Add(q, 2*8), unsafe.Add(p, 2*8)
		}
		if n&1 != 0 {
			r = load1(p, 0).MulAdd(load1(q, 0), r)
		}
		r = r.ConcatAddPairs(r).Mul(va)
		if keep != 0 {
			r = load1(y, 0).Mul(vb).Add(r)
		}
		store1(y, 0, r)
		y, a = unsafe.Add(y, incY*8), unsafe.Add(a, lda*8)
	}
}
