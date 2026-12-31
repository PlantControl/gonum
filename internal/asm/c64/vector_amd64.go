// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c64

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

func load4(p unsafe.Pointer, i int) archsimd.Float32x8 {
	return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p, i*8)))
}

func store4(p unsafe.Pointer, i int, v archsimd.Float32x8) {
	v.StoreArray((*[8]float32)(unsafe.Add(p, i*8)))
}

func load2(p unsafe.Pointer, i int) archsimd.Float32x4 {
	return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(p, i*8)))
}

func store2(p unsafe.Pointer, i int, v archsimd.Float32x4) {
	v.StoreArray((*[4]float32)(unsafe.Add(p, i*8)))
}

// load1 returns element i and a zero.
func load1(p unsafe.Pointer, i int) archsimd.Float32x4 {
	return archsimd.Uint64x2{}.SetElem(0, *(*uint64)(unsafe.Add(p, i*8))).ReshapeToUint32s().BitsToFloat32()
}

// store1 stores the first element of v.
func store1(p unsafe.Pointer, i int, v archsimd.Float32x4) {
	*(*uint64)(unsafe.Add(p, i*8)) = v.ToBits().ReshapeToUint64s().Elem(0)
}

// pair returns the elements 0 and inc.
func pair(p unsafe.Pointer, inc uintptr) archsimd.Float32x4 {
	v := archsimd.Uint64x2{}.SetElem(0, *(*uint64)(p))
	return v.SetElem(1, *(*uint64)(unsafe.Add(p, inc*8))).ReshapeToUint32s().BitsToFloat32()
}

// storePair stores v to the elements 0 and inc.
func storePair(p unsafe.Pointer, inc uintptr, v archsimd.Float32x4) {
	u := v.ToBits().ReshapeToUint64s()
	*(*uint64)(p) = u.Elem(0)
	*(*uint64)(unsafe.Add(p, inc*8)) = u.Elem(1)
}

// swapBytes exchanges the real and imaginary parts in a byte shuffle.
var swapBytes = [32]int8{
	4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11,
	4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11,
}

func swapIndex() archsimd.Int8x32 { return archsimd.LoadInt8x32Array(&swapBytes) }

// swap4 exchanges the real and imaginary parts. s must be swapIndex().
func swap4(v archsimd.Float32x8, s archsimd.Int8x32) archsimd.Float32x8 {
	return v.ToBits().ReshapeToUint8s().LookupModOrZeroGrouped(s).ReshapeToUint32s().BitsToFloat32()
}

// swap2 is swap4 for half a vector.
func swap2(v archsimd.Float32x4, s archsimd.Int8x32) archsimd.Float32x4 {
	return v.ToBits().ReshapeToUint8s().LookupModOrZero(s.Lo()).ReshapeToUint32s().BitsToFloat32()
}

// factor holds a complex factor for multiplications.
type factor struct {
	re, im archsimd.Float32x8 // im holds -imag, imag.
	swap   archsimd.Int8x32
}

func newFactor(alpha complex64) factor {
	im := [2]float32{-imag(alpha), imag(alpha)}
	return factor{
		re:   archsimd.BroadcastFloat32x8(real(alpha)),
		im:   archsimd.BroadcastUint64x4(*(*uint64)(unsafe.Pointer(&im))).ReshapeToUint32s().BitsToFloat32(),
		swap: swapIndex(),
	}
}

func (f *factor) mul4(x archsimd.Float32x8) archsimd.Float32x8 {
	return x.Mul(f.re).Add(swap4(x, f.swap).Mul(f.im))
}

func (f *factor) mul2(x archsimd.Float32x4) archsimd.Float32x4 {
	return x.Mul(f.re.Lo()).Add(swap2(x, f.swap).Mul(f.im.Lo()))
}

// halfFactor is a factor for strided vectors.
type halfFactor struct {
	re, im archsimd.Float32x4
	swap   archsimd.Int8x32
}

func newHalfFactor(alpha complex64) halfFactor {
	f := newFactor(alpha)
	return halfFactor{re: f.re.Lo(), im: f.im.Lo(), swap: f.swap}
}

func (f *halfFactor) mul(x archsimd.Float32x4) archsimd.Float32x4 {
	return x.Mul(f.re).Add(swap2(x, f.swap).Mul(f.im))
}

// checkInc panics if x[i] or x[i+(n-1)*inc] is out of range.
func checkInc(x []complex64, n, inc, i uintptr) {
	_ = x[i]
	_ = x[i+(n-1)*inc]
}

func ptr(x []complex64) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(x)) }
