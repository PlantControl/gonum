// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"
)

// Ger copies a strided y into a contiguous buffer, gebuf elements at a time.
// Clearing the buffer takes time, so a y with up to geshort elements uses a
// smaller one.
const (
	gebuf   = 256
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
	for ; n >= 8; n -= 8 {
		store8(dst, 0, quad(x, incX).Enlarge().SetHi(quad(unsafe.Add(x, 4*incX*4), incX)))
		dst, x = unsafe.Add(dst, 8*4), unsafe.Add(x, 8*incX*4)
	}
	if n&4 != 0 {
		store4(dst, 0, quad(x, incX))
		dst, x = unsafe.Add(dst, 4*4), unsafe.Add(x, 4*incX*4)
	}
	for n &= 3; n != 0; n-- {
		*(*uint32)(dst) = *(*uint32)(x)
		dst, x = unsafe.Add(dst, 4), unsafe.Add(x, incX*4)
	}
}

// Ger performs the rank-one operation
//
//	A += alpha * x * yᵀ
//
// where A is an m×n dense matrix, x and y are vectors, and alpha is a scalar.
//
//go:nocheckptr
func Ger(m, n uintptr, alpha float32, x []float32, incX uintptr, y []float32, incY uintptr, a []float32, lda uintptr) {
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
				*elem(pa, j) += float32(t * *elem(py, j*incY))
			}
			px, pa = unsafe.Add(px, incX*4), unsafe.Add(pa, lda*4)
		}
		return
	}
	if incY == 1 {
		gerRows(int(m), int(n), alpha, px, incX, py, pa, lda)
		return
	}
	if n <= geshort {
		var buf [geshort]float32
		p := unsafe.Pointer(&buf)
		pack(p, py, n, incY)
		gerRows(int(m), int(n), alpha, px, incX, p, pa, lda)
		return
	}
	gerPacked(m, n, alpha, px, incX, py, incY, pa, lda)
}

// gerPacked is gerRows for a strided y.
func gerPacked(m, n uintptr, alpha float32, px unsafe.Pointer, incX uintptr, py unsafe.Pointer, incY uintptr, pa unsafe.Pointer, lda uintptr) {
	var buf [gebuf]float32
	for j := uintptr(0); j < n; j += gebuf {
		nb := min(n-j, gebuf)
		pack(unsafe.Pointer(&buf), unsafe.Add(py, j*incY*4), nb, incY)
		gerRows(int(m), int(nb), alpha, px, incX, unsafe.Pointer(&buf), unsafe.Add(pa, j*4), lda)
	}
}

//go:nocheckptr
func gerRows(m, n int, alpha float32, x unsafe.Pointer, incX uintptr, y, a unsafe.Pointer, lda uintptr) {
	va := archsimd.BroadcastFloat32x8(alpha)
	for ; m >= 4; m -= 4 {
		q, p0, p1 := y, a, unsafe.Add(a, lda*4)
		p2, p3 := unsafe.Add(a, 2*lda*4), unsafe.Add(a, 3*lda*4)
		t0 := splat(x, 0).Mul(va)
		t1 := splat(x, incX).Mul(va)
		t2 := splat(x, 2*incX).Mul(va)
		t3 := splat(x, 3*incX).Mul(va)
		for j := n; j >= 16; j -= 16 {
			u, v := load8(q, 0), load8(q, 8)
			store8(p0, 0, u.Mul(t0).Add(load8(p0, 0)))
			store8(p0, 8, v.Mul(t0).Add(load8(p0, 8)))
			store8(p1, 0, u.Mul(t1).Add(load8(p1, 0)))
			store8(p1, 8, v.Mul(t1).Add(load8(p1, 8)))
			store8(p2, 0, u.Mul(t2).Add(load8(p2, 0)))
			store8(p2, 8, v.Mul(t2).Add(load8(p2, 8)))
			store8(p3, 0, u.Mul(t3).Add(load8(p3, 0)))
			store8(p3, 8, v.Mul(t3).Add(load8(p3, 8)))
			p0, p1 = unsafe.Add(p0, 16*4), unsafe.Add(p1, 16*4)
			p2, p3 = unsafe.Add(p2, 16*4), unsafe.Add(p3, 16*4)
			q = unsafe.Add(q, 16*4)
		}
		if n&8 != 0 {
			u := load8(q, 0)
			store8(p0, 0, u.Mul(t0).Add(load8(p0, 0)))
			store8(p1, 0, u.Mul(t1).Add(load8(p1, 0)))
			store8(p2, 0, u.Mul(t2).Add(load8(p2, 0)))
			store8(p3, 0, u.Mul(t3).Add(load8(p3, 0)))
			p0, p1 = unsafe.Add(p0, 8*4), unsafe.Add(p1, 8*4)
			p2, p3 = unsafe.Add(p2, 8*4), unsafe.Add(p3, 8*4)
			q = unsafe.Add(q, 8*4)
		}
		if n&4 != 0 {
			u := load4(q, 0)
			store4(p0, 0, u.Mul(t0.Lo()).Add(load4(p0, 0)))
			store4(p1, 0, u.Mul(t1.Lo()).Add(load4(p1, 0)))
			store4(p2, 0, u.Mul(t2.Lo()).Add(load4(p2, 0)))
			store4(p3, 0, u.Mul(t3.Lo()).Add(load4(p3, 0)))
			p0, p1 = unsafe.Add(p0, 4*4), unsafe.Add(p1, 4*4)
			p2, p3 = unsafe.Add(p2, 4*4), unsafe.Add(p3, 4*4)
			q = unsafe.Add(q, 4*4)
		}
		if n&2 != 0 {
			u := load2(q, 0)
			store2(p0, 0, u.Mul(t0.Lo()).Add(load2(p0, 0)))
			store2(p1, 0, u.Mul(t1.Lo()).Add(load2(p1, 0)))
			store2(p2, 0, u.Mul(t2.Lo()).Add(load2(p2, 0)))
			store2(p3, 0, u.Mul(t3.Lo()).Add(load2(p3, 0)))
			p0, p1 = unsafe.Add(p0, 2*4), unsafe.Add(p1, 2*4)
			p2, p3 = unsafe.Add(p2, 2*4), unsafe.Add(p3, 2*4)
			q = unsafe.Add(q, 2*4)
		}
		if n&1 != 0 {
			u := load1(q, 0)
			store1(p0, 0, u.Mul(t0.Lo()).Add(load1(p0, 0)))
			store1(p1, 0, u.Mul(t1.Lo()).Add(load1(p1, 0)))
			store1(p2, 0, u.Mul(t2.Lo()).Add(load1(p2, 0)))
			store1(p3, 0, u.Mul(t3.Lo()).Add(load1(p3, 0)))
		}
		x, a = unsafe.Add(x, 4*incX*4), unsafe.Add(a, 4*lda*4)
	}
	for ; m > 0; m-- {
		t := splat(x, 0).Mul(va)
		q, p := y, a
		for j := n; j >= 8; j -= 8 {
			store8(p, 0, load8(q, 0).Mul(t).Add(load8(p, 0)))
			q, p = unsafe.Add(q, 8*4), unsafe.Add(p, 8*4)
		}
		if n&4 != 0 {
			store4(p, 0, load4(q, 0).Mul(t.Lo()).Add(load4(p, 0)))
			q, p = unsafe.Add(q, 4*4), unsafe.Add(p, 4*4)
		}
		if n&2 != 0 {
			store2(p, 0, load2(q, 0).Mul(t.Lo()).Add(load2(p, 0)))
			q, p = unsafe.Add(q, 2*4), unsafe.Add(p, 2*4)
		}
		if n&1 != 0 {
			store1(p, 0, load1(q, 0).Mul(t.Lo()).Add(load1(p, 0)))
		}
		x, a = unsafe.Add(x, incX*4), unsafe.Add(a, lda*4)
	}
}
