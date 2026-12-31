// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package c64

// scalUnitaryPairToGeneric is ScalUnitaryPairTo without vector instructions.
func scalUnitaryPairToGeneric(dst, dsti []complex64, alpha complex64, x []complex64) {
	dst, dsti = dst[:len(x)], dsti[:len(x)]
	for i, v := range x {
		if alpha != 1 {
			v *= alpha
		}
		dst[i] = v
		dsti[i] = complex(-imag(v), real(v))
	}
}
