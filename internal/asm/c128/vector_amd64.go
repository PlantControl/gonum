// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

import (
	"simd/archsimd"
	"unsafe"

	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// useAVX reports whether the CPU has AVX2 and FMA, which the vector kernels
// need. Without them the generic functions replace the kernels.
var useAVX = gemm.Float64.MR != 0

// Package f64 explains why the kernels advance pointers and why they process
// the last elements with vector instructions.

func load2(p unsafe.Pointer, i int) archsimd.Float64x4 {
	return archsimd.LoadFloat64x4Array((*[4]float64)(unsafe.Add(p, i*16)))
}

func store2(p unsafe.Pointer, i int, v archsimd.Float64x4) {
	v.StoreArray((*[4]float64)(unsafe.Add(p, i*16)))
}

func load1(p unsafe.Pointer, i int) archsimd.Float64x2 {
	return archsimd.LoadFloat64x2Array((*[2]float64)(unsafe.Add(p, i*16)))
}

// pair returns the elements 0 and inc.
func pair(p unsafe.Pointer, inc uintptr) archsimd.Float64x4 {
	return load1(p, 0).Enlarge().SetHi(load1(unsafe.Add(p, inc*16), 0))
}

func store1(p unsafe.Pointer, i int, v archsimd.Float64x2) {
	v.StoreArray((*[2]float64)(unsafe.Add(p, i*16)))
}

// swapBytes exchanges the real and imaginary parts in a byte shuffle.
var swapBytes = [32]int8{
	8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
	8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
}

func swapIndex() archsimd.Int8x32 { return archsimd.LoadInt8x32Array(&swapBytes) }

// swap2 exchanges the real and imaginary parts. s must be swapIndex().
func swap2(v archsimd.Float64x4, s archsimd.Int8x32) archsimd.Float64x4 {
	return v.ToBits().ReshapeToUint8s().LookupModOrZeroGrouped(s).ReshapeToUint64s().BitsToFloat64()
}

// swap1 is swap2 for half a vector.
func swap1(v archsimd.Float64x2, s archsimd.Int8x32) archsimd.Float64x2 {
	return v.ToBits().ReshapeToUint8s().LookupModOrZero(s.Lo()).ReshapeToUint64s().BitsToFloat64()
}

// factor holds a complex factor for multiplications.
type factor struct {
	re, im archsimd.Float64x4 // im holds -imag, imag.
	swap   archsimd.Int8x32
}

func newFactor(alpha complex128) factor {
	im := archsimd.BroadcastFloat64x2(-imag(alpha)).InterleaveLo(archsimd.BroadcastFloat64x2(imag(alpha)))
	return factor{
		re:   archsimd.BroadcastFloat64x4(real(alpha)),
		im:   im.Enlarge().SetHi(im),
		swap: swapIndex(),
	}
}

func (f *factor) mul2(x archsimd.Float64x4) archsimd.Float64x4 {
	return x.Mul(f.re).Add(swap2(x, f.swap).Mul(f.im))
}

func (f *factor) mul1(x archsimd.Float64x2) archsimd.Float64x2 {
	return x.Mul(f.re.Lo()).Add(swap1(x, f.swap).Mul(f.im.Lo()))
}

// halfFactor is a factor for strided vectors.
type halfFactor struct {
	re, im archsimd.Float64x2
	swap   archsimd.Int8x32
}

func newHalfFactor(alpha complex128) halfFactor {
	f := newFactor(alpha)
	return halfFactor{re: f.re.Lo(), im: f.im.Lo(), swap: f.swap}
}

func (f *halfFactor) mul(x archsimd.Float64x2) archsimd.Float64x2 {
	return x.Mul(f.re).Add(swap1(x, f.swap).Mul(f.im))
}

// checkInc panics if x[i] or x[i+(n-1)*inc] is out of range.
func checkInc(x []complex128, n, inc, i uintptr) {
	_ = x[i]
	_ = x[i+(n-1)*inc]
}

func ptr(x []complex128) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(x)) }
