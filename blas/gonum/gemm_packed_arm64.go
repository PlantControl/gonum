// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

// Limits measured on an Apple M1 Pro.
const (
	// gemmPackedMinPlain is gemmPackedMinWork for products without transposed
	// matrices, which have fast unpacked loops too.
	gemmPackedMinPlain = 5 << 10
	// gemmPackedWorkerWork is the smallest number of multiplications for which
	// it pays to start another goroutine.
	gemmPackedWorkerWork = 1 << 18
)
