// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && !noasm && !gccgo && !safe

package layout_test

// Change the testdata path for calculations done with the Go SIMD kernels.
// Isomap finds the layouts of symmetric graphs only up to a rotation, so
// rounding differences can rotate the images.
func init() {
	tag = "_simd"
}
