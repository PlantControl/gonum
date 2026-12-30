// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

// Block sizes and limits of packed matrix multiplication.
const (
	// gemmPackedRows is the number of rows of A packed at once. It must be a
	// multiple of every gemm.Shape.MR.
	gemmPackedRows = 96
	// gemmPackedDepth is the number of columns of A and rows of B packed at once.
	gemmPackedDepth = 256
	// gemmPackedCols is the largest number of columns of B packed at once.
	gemmPackedCols = 1536

	// Smaller products do not repay the copies.
	gemmPackedMinRows  = 4
	gemmPackedMinDepth = 4
	gemmPackedMinWork  = 1 << 12

	// gemmPackedWorkerWork is the smallest number of multiplications for which
	// it pays to start another goroutine.
	gemmPackedWorkerWork = 1 << 19

	// gemmPackedTriangle is the order up to which triangular solves and
	// products are not split.
	gemmPackedTriangle = 16
	// gemmPackedMinSplit is the smallest number of multiplications in a
	// triangular operation that is split.
	gemmPackedMinSplit = 1 << 15
	// gemmPackedDiagonal is the order up to which a triangle of a symmetric
	// update is computed as a full square.
	gemmPackedDiagonal = 48
)

// roundUp returns the smallest multiple of m that is at least n.
func roundUp(n, m int) int {
	return (n + m - 1) / m * m
}
