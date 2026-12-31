// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f64

import (
	"simd/archsimd"
	"unsafe"
)

// SwapUnitary exchanges corresponding elements of x and y.
//
//go:nocheckptr
func SwapUnitary(x, y []float64) {
	n := len(x)
	if n < 4 || !useAVX || len(y) < n || !disjoint(x, y) {
		for i, v := range x {
			x[i], y[i] = y[i], v
		}
		return
	}
	px, py := ptr(x), ptr(y)
	for ; n >= 8; n -= 8 {
		u0, v0 := load4(px, 0), load4(py, 0)
		u1, v1 := load4(px, 4), load4(py, 4)
		store4(px, 0, v0)
		store4(py, 0, u0)
		store4(px, 4, v1)
		store4(py, 4, u1)
		px, py = unsafe.Add(px, 8*8), unsafe.Add(py, 8*8)
	}
	if n >= 4 {
		u, v := load4(px, 0), load4(py, 0)
		store4(px, 0, v)
		store4(py, 0, u)
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	for n &= 3; n != 0; n-- {
		u, v := load1(px, 0), load1(py, 0)
		store1(px, 0, v)
		store1(py, 0, u)
		px, py = unsafe.Add(px, 8), unsafe.Add(py, 8)
	}
}

// RotUnitary applies a plane rotation to x and y.
//
//go:nocheckptr
func RotUnitary(x, y []float64, c, s float64) {
	n := len(x)
	if n < 4 || !useAVX || len(y) < n || !disjoint(x, y) {
		for i, vx := range x {
			vy := y[i]
			x[i], y[i] = c*vx+s*vy, c*vy-s*vx
		}
		return
	}
	px, py := ptr(x), ptr(y)
	vc, vs := archsimd.BroadcastFloat64x4(c), archsimd.BroadcastFloat64x4(s)
	for ; n >= 8; n -= 8 {
		u0, v0 := load4(px, 0), load4(py, 0)
		u1, v1 := load4(px, 4), load4(py, 4)
		store4(px, 0, vc.Mul(u0).Add(vs.Mul(v0)))
		store4(py, 0, vc.Mul(v0).Sub(vs.Mul(u0)))
		store4(px, 4, vc.Mul(u1).Add(vs.Mul(v1)))
		store4(py, 4, vc.Mul(v1).Sub(vs.Mul(u1)))
		px, py = unsafe.Add(px, 8*8), unsafe.Add(py, 8*8)
	}
	if n >= 4 {
		u, v := load4(px, 0), load4(py, 0)
		store4(px, 0, vc.Mul(u).Add(vs.Mul(v)))
		store4(py, 0, vc.Mul(v).Sub(vs.Mul(u)))
		px, py = unsafe.Add(px, 4*8), unsafe.Add(py, 4*8)
	}
	for n &= 3; n != 0; n-- {
		u, v := load1(px, 0), load1(py, 0)
		store1(px, 0, vc.Lo().Mul(u).Add(vs.Lo().Mul(v)))
		store1(py, 0, vc.Lo().Mul(v).Sub(vs.Lo().Mul(u)))
		px, py = unsafe.Add(px, 8), unsafe.Add(py, 8)
	}
}

// disjoint reports whether x and the first len(x) elements of y do not share
// memory. x must not be empty and y must not be shorter than x.
func disjoint(x, y []float64) bool {
	n := uintptr(len(x)) * unsafe.Sizeof(x[0])
	px, py := uintptr(unsafe.Pointer(&x[0])), uintptr(unsafe.Pointer(&y[0]))
	return px+n <= py || py+n <= px
}
