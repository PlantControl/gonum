// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !arm64

package gonum

// Limits measured on a 2.1 GHz Intel Xeon with AVX-512.
const (
	// gemmPackedMinPlain is gemmPackedMinWork for products without transposed
	// matrices.
	gemmPackedMinPlain = gemmPackedMinWork
	// gemmPackedWorkerWork is the smallest number of multiplications for which
	// it pays to start another goroutine.
	gemmPackedWorkerWork = 1 << 20
)
