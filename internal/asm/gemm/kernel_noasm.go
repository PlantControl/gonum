// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (!amd64 && !arm64) || noasm || gccgo || safe

package gemm

// Float64 and Float32 have no kernels in this build.
var Float64, Float32 Shape

// Dkernel panics because there are no kernels in this build.
func Dkernel(nr, k int, a, b, c *float64, ldc int) {
	panic("gemm: no kernel")
}

// Skernel panics because there are no kernels in this build.
func Skernel(nr, k int, a, b, c *float32, ldc int) {
	panic("gemm: no kernel")
}
