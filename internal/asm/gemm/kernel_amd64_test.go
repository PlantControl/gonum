// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

import "testing"

// TestKernelsAVX2 tests the AVX2 kernels on CPUs that use the AVX-512 kernels.
func TestKernelsAVX2(t *testing.T) {
	if cpuLevel < levelAVX2 {
		t.Skip("no AVX2")
	}
	defer func(l level) { cpuLevel = l }(cpuLevel)
	cpuLevel = levelAVX2
	testKernel(t, shape(levelAVX2, 8), Dkernel)
	testKernel(t, shape(levelAVX2, 4), Skernel)
	testPack(t, shape(levelAVX2, 8), DpackRows, DpackCols)
	testPack(t, shape(levelAVX2, 4), SpackRows, SpackCols)
}
