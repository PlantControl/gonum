// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (!amd64 && !arm64) || (arm64 && (!go1.28 || !goexperiment.simdstable)) || noasm || gccgo || safe

package f64

// SwapUnitary exchanges corresponding elements of x and y.
func SwapUnitary(x, y []float64) {
	for i, v := range x {
		x[i], y[i] = y[i], v
	}
}

// RotUnitary applies a plane rotation to x and y.
func RotUnitary(x, y []float64, c, s float64) {
	for i, vx := range x {
		vy := y[i]
		x[i], y[i] = c*vx+s*vy, c*vy-s*vx
	}
}
