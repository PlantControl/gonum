// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"simd/archsimd"
	"unsafe"
)

// Sum is
//
//	var sum float32
//	for _, v := range x {
//		sum += v
//	}
//	return sum
//
//go:nocheckptr
func Sum(x []float32) float32 {
	n := len(x)
	if n < 8 || !useAVX {
		var sum float32
		for _, v := range x {
			sum += v
		}
		return sum
	}
	px := ptr(x)
	var s0 archsimd.Float32x8
	if n >= 32 {
		var s1, s2, s3 archsimd.Float32x8
		for ; n >= 32; n -= 32 {
			s0 = s0.Add(load8(px, 0))
			s1 = s1.Add(load8(px, 8))
			s2 = s2.Add(load8(px, 16))
			s3 = s3.Add(load8(px, 24))
			px = unsafe.Add(px, 32*4)
		}
		s0 = s0.Add(s1).Add(s2.Add(s3))
	}
	if n&16 != 0 {
		s0 = s0.Add(load8(px, 0))
		s0 = s0.Add(load8(px, 8))
		px = unsafe.Add(px, 16*4)
	}
	if n&8 != 0 {
		s0 = s0.Add(load8(px, 0))
		px = unsafe.Add(px, 8*4)
	}
	r := s0.Lo().Add(s0.Hi())
	if n&4 != 0 {
		r = r.Add(load4(px, 0))
		px = unsafe.Add(px, 4*4)
	}
	if n&2 != 0 {
		r = r.Add(load2(px, 0))
		px = unsafe.Add(px, 2*4)
	}
	if n&1 != 0 {
		r = r.Add(load1(px, 0))
	}
	return sum4(r)
}
