// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

import (
	"math"
	"simd/archsimd"
	"unsafe"
)

// ScalUnitaryPairTo is
//
//	for i, v := range x {
//		dst[i] = alpha * v
//		dsti[i] = complex(-imag(dst[i]), real(dst[i]))
//	}
//
// dst and dsti must be at least as long as x.
//
//go:nocheckptr
func ScalUnitaryPairTo(dst, dsti []complex128, alpha complex128, x []complex128) {
	n := len(x)
	dst, dsti = dst[:n], dsti[:n]
	if !useAVX {
		scalUnitaryPairToGeneric(dst, dsti, alpha, x)
		return
	}
	// A comparison of integers avoids a scalar float operation; see package f64.
	scale := math.Float64bits(real(alpha)) != 0x3ff<<52 || math.Float64bits(imag(alpha))<<1 != 0
	f, pd, pi, px := newFactor(alpha), ptr(dst), ptr(dsti), ptr(x)
	const sign = 1 << 63
	neg1 := archsimd.Uint64x2{}.SetElem(0, sign)
	neg := neg1.Enlarge().SetHi(neg1)
	for ; n >= 4; n -= 4 {
		u, v := load2(px, 0), load2(px, 2)
		if scale {
			u, v = f.mul2(u), f.mul2(v)
		}
		store2(pd, 0, u)
		store2(pd, 2, v)
		store2(pi, 0, swap2(u, f.swap).ToBits().Xor(neg).BitsToFloat64())
		store2(pi, 2, swap2(v, f.swap).ToBits().Xor(neg).BitsToFloat64())
		px, pd, pi = unsafe.Add(px, 4*16), unsafe.Add(pd, 4*16), unsafe.Add(pi, 4*16)
	}
	if n&2 != 0 {
		u := load2(px, 0)
		if scale {
			u = f.mul2(u)
		}
		store2(pd, 0, u)
		store2(pi, 0, swap2(u, f.swap).ToBits().Xor(neg).BitsToFloat64())
		px, pd, pi = unsafe.Add(px, 2*16), unsafe.Add(pd, 2*16), unsafe.Add(pi, 2*16)
	}
	if n&1 != 0 {
		u := load1(px, 0)
		if scale {
			u = f.mul1(u)
		}
		store1(pd, 0, u)
		store1(pi, 0, swap1(u, f.swap).ToBits().Xor(neg1).BitsToFloat64())
	}
}
