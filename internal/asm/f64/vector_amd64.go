// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f64

import (
	"simd/archsimd"
	"unsafe"

	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// useAVX reports whether the CPU has AVX2 and FMA, which the vector kernels
// need. Without them the kernels run scalar loops.
var useAVX = gemm.Float64.MR != 0

// The scalar floating-point instructions that the compiler emits are legacy SSE
// instructions. They are slow while the upper halves of the vector registers are
// in use, so the kernels also process the last elements with vector
// instructions. load1 and store1 move single elements as integers for the same
// reason.
//
// The kernels advance their pointers instead of an index, because the compiler
// folds only constant offsets into vector loads and stores. The last step can
// move a pointer past the end of its array. Kernels do that only where no call
// follows, and are marked nocheckptr because the race detector rejects it.

func load4(p unsafe.Pointer, i int) archsimd.Float64x4 {
	return archsimd.LoadFloat64x4Array((*[4]float64)(unsafe.Add(p, i*8)))
}

func load2(p unsafe.Pointer, i int) archsimd.Float64x2 {
	return archsimd.LoadFloat64x2Array((*[2]float64)(unsafe.Add(p, i*8)))
}

// load1 returns element i and a zero.
func load1(p unsafe.Pointer, i int) archsimd.Float64x2 {
	return archsimd.Uint64x2{}.SetElem(0, *(*uint64)(unsafe.Add(p, i*8))).BitsToFloat64()
}

// splat returns a vector with element i in all its elements.
func splat(p unsafe.Pointer, i uintptr) archsimd.Float64x4 {
	return archsimd.BroadcastUint64x4(*(*uint64)(unsafe.Add(p, i*8))).BitsToFloat64()
}

func store4(p unsafe.Pointer, i int, v archsimd.Float64x4) {
	v.StoreArray((*[4]float64)(unsafe.Add(p, i*8)))
}

func store2(p unsafe.Pointer, i int, v archsimd.Float64x2) {
	v.StoreArray((*[2]float64)(unsafe.Add(p, i*8)))
}

// store1 stores the first element of v.
func store1(p unsafe.Pointer, i int, v archsimd.Float64x2) {
	*(*uint64)(unsafe.Add(p, i*8)) = v.ToBits().Elem(0)
}

// pair returns the elements at index i of the arrays at p and q.
func pair(p, q unsafe.Pointer, i uintptr) archsimd.Float64x2 {
	v := archsimd.Uint64x2{}.SetElem(0, *(*uint64)(unsafe.Add(p, i*8)))
	return v.SetElem(1, *(*uint64)(unsafe.Add(q, i*8))).BitsToFloat64()
}

// sum2 returns the sum of the elements of v.
func sum2(v archsimd.Float64x2) float64 { return v.ConcatAddPairs(v).Elem(0) }

// checkInc panics if x[i] or x[i+(n-1)*inc] is out of range.
func checkInc(x []float64, n, inc, i uintptr) {
	_ = x[i]
	_ = x[i+(n-1)*inc]
}

func ptr(x []float64) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(x)) }

// elem returns a pointer to element i of the array at p.
func elem(p unsafe.Pointer, i uintptr) *float64 { return (*float64)(unsafe.Add(p, i*8)) }
