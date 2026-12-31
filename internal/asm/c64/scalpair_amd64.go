// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c64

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
func ScalUnitaryPairTo(dst, dsti []complex64, alpha complex64, x []complex64) {
	n := len(x)
	dst, dsti = dst[:n], dsti[:n]
	if !useAVX {
		scalUnitaryPairToGeneric(dst, dsti, alpha, x)
		return
	}
	// A comparison of integers avoids a scalar float operation; see package f64.
	scale := math.Float32bits(real(alpha)) != 0x7f<<23 || math.Float32bits(imag(alpha))<<1 != 0
	f, pd, pi, px := newFactor(alpha), ptr(dst), ptr(dsti), ptr(x)
	const sign = 1 << 31
	neg := archsimd.BroadcastUint64x4(sign).ReshapeToUint32s()
	for ; n >= 8; n -= 8 {
		u, v := load4(px, 0), load4(px, 4)
		if scale {
			u, v = f.mul4(u), f.mul4(v)
		}
		store4(pd, 0, u)
		store4(pd, 4, v)
		store4(pi, 0, swap4(u, f.swap).ToBits().Xor(neg).BitsToFloat32())
		store4(pi, 4, swap4(v, f.swap).ToBits().Xor(neg).BitsToFloat32())
		px, pd, pi = unsafe.Add(px, 8*8), unsafe.Add(pd, 8*8), unsafe.Add(pi, 8*8)
	}
	if n&4 != 0 {
		u := load4(px, 0)
		if scale {
			u = f.mul4(u)
		}
		store4(pd, 0, u)
		store4(pi, 0, swap4(u, f.swap).ToBits().Xor(neg).BitsToFloat32())
		px, pd, pi = unsafe.Add(px, 4*8), unsafe.Add(pd, 4*8), unsafe.Add(pi, 4*8)
	}
	for n &= 3; n != 0; n-- {
		u := load1(px, 0)
		if scale {
			u = f.mul2(u)
		}
		store1(pd, 0, u)
		store1(pi, 0, swap2(u, f.swap).ToBits().Xor(neg.Lo()).BitsToFloat32())
		px, pd, pi = unsafe.Add(px, 8), unsafe.Add(pd, 8), unsafe.Add(pi, 8)
	}
}
