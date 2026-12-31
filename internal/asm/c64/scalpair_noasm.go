// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !amd64 || !go1.28 || !goexperiment.simdstable || noasm || gccgo || safe

package c64

// ScalUnitaryPairTo is
//
//	for i, v := range x {
//		dst[i] = alpha * v
//		dsti[i] = complex(-imag(dst[i]), real(dst[i]))
//	}
//
// dst and dsti must be at least as long as x.
func ScalUnitaryPairTo(dst, dsti []complex64, alpha complex64, x []complex64) {
	scalUnitaryPairToGeneric(dst, dsti, alpha, x)
}
