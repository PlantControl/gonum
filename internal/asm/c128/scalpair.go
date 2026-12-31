// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package c128

// scalUnitaryPairToGeneric is ScalUnitaryPairTo without vector instructions.
func scalUnitaryPairToGeneric(dst, dsti []complex128, alpha complex128, x []complex128) {
	dst, dsti = dst[:len(x)], dsti[:len(x)]
	for i, v := range x {
		if alpha != 1 {
			v *= alpha
		}
		dst[i] = v
		dsti[i] = complex(-imag(v), real(v))
	}
}
