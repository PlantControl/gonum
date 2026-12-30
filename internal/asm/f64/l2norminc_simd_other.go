// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !amd64 && go1.28 && goexperiment.simdstable && !safe && !noasm && !gccgo

package f64

func l2NormIncHardwareSIMD(x []float64, n, incX uintptr) (float64, bool) {
	return 0, false
}
