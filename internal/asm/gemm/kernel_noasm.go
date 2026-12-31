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

// DpackRows panics because there are no kernels in this build.
func DpackRows(k int, a *float64, lda int, dst *float64, alpha float64) (done int, zero bool) {
	panic("gemm: no kernel")
}

// DpackCols panics because there are no kernels in this build.
func DpackCols(k int, a *float64, lda int, dst *float64, alpha float64) (zero bool) {
	panic("gemm: no kernel")
}

// SpackRows panics because there are no kernels in this build.
func SpackRows(k int, a *float32, lda int, dst *float32, alpha float32) (done int, zero bool) {
	panic("gemm: no kernel")
}

// SpackCols panics because there are no kernels in this build.
func SpackCols(k int, a *float32, lda int, dst *float32, alpha float32) (zero bool) {
	panic("gemm: no kernel")
}
