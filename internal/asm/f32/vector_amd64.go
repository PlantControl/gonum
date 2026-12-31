// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"

	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// useAVX reports whether the CPU has AVX2 and FMA, which the vector kernels
// need. Without them the kernels run scalar loops.
var useAVX = gemm.Float32.MR != 0

// Package f64 explains why the kernels advance pointers and why they process
// the last elements with vector instructions.

func load8(p unsafe.Pointer, i int) archsimd.Float32x8 {
	return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p, i*4)))
}

func load4(p unsafe.Pointer, i int) archsimd.Float32x4 {
	return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(p, i*4)))
}

// load2 returns the elements i and i+1 and two zeros.
func load2(p unsafe.Pointer, i int) archsimd.Float32x4 {
	return archsimd.Uint64x2{}.SetElem(0, *(*uint64)(unsafe.Add(p, i*4))).ReshapeToUint32s().BitsToFloat32()
}

// load1 returns element i and three zeros.
func load1(p unsafe.Pointer, i int) archsimd.Float32x4 {
	return archsimd.Uint32x4{}.SetElem(0, *(*uint32)(unsafe.Add(p, i*4))).BitsToFloat32()
}

// splat returns a vector with element i in all its elements.
func splat(p unsafe.Pointer, i uintptr) archsimd.Float32x8 {
	return archsimd.BroadcastUint32x8(*(*uint32)(unsafe.Add(p, i*4))).BitsToFloat32()
}

// quad returns the elements 0, inc, 2*inc and 3*inc.
func quad(p unsafe.Pointer, inc uintptr) archsimd.Float32x4 {
	v := archsimd.Uint32x4{}.SetElem(0, *(*uint32)(p))
	v = v.SetElem(1, *(*uint32)(unsafe.Add(p, inc*4)))
	v = v.SetElem(2, *(*uint32)(unsafe.Add(p, 2*inc*4)))
	return v.SetElem(3, *(*uint32)(unsafe.Add(p, 3*inc*4))).BitsToFloat32()
}

func widen(v archsimd.Float32x4) archsimd.Float64x4 { return v.Enlarge().ConvertToFloat64() }

// The wide functions load elements and convert them to float64.

func wide4(p unsafe.Pointer, i int) archsimd.Float64x4 {
	return widen(load4(p, i))
}

func wide2(p unsafe.Pointer, i int) archsimd.Float64x2 { return load2(p, i).ConvertToFloat64() }

func wide1(p unsafe.Pointer, i int) archsimd.Float64x2 { return load1(p, i).ConvertToFloat64() }

func store8(p unsafe.Pointer, i int, v archsimd.Float32x8) {
	v.StoreArray((*[8]float32)(unsafe.Add(p, i*4)))
}

func store4(p unsafe.Pointer, i int, v archsimd.Float32x4) {
	v.StoreArray((*[4]float32)(unsafe.Add(p, i*4)))
}

// store2 stores the first two elements of v.
func store2(p unsafe.Pointer, i int, v archsimd.Float32x4) {
	*(*uint64)(unsafe.Add(p, i*4)) = v.ToBits().ReshapeToUint64s().Elem(0)
}

// store1 stores the first element of v.
func store1(p unsafe.Pointer, i int, v archsimd.Float32x4) {
	*(*uint32)(unsafe.Add(p, i*4)) = v.ToBits().Elem(0)
}

// sum4 returns the sum of the elements of v.
func sum4(v archsimd.Float32x4) float32 {
	v = v.ConcatAddPairs(v)
	return v.ConcatAddPairs(v).Elem(0)
}

// checkInc panics if x[i] or x[i+(n-1)*inc] is out of range.
func checkInc(x []float32, n, inc, i uintptr) {
	_ = x[i]
	_ = x[i+(n-1)*inc]
}

func ptr(x []float32) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(x)) }

// elem returns a pointer to element i of the array at p.
func elem(p unsafe.Pointer, i uintptr) *float32 { return (*float32)(unsafe.Add(p, i*4)) }
