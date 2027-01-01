// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

// Limits of packed matrix multiplication. Package gemm chooses the block sizes.
const (
	// Smaller products do not repay the copies.
	gemmPackedMinRows  = 4
	gemmPackedMinDepth = 4
	gemmPackedMinWork  = 1 << 9
	// A product with a matrix in which fewer than one in gemmPackedSparsity
	// elements is not zero is not packed if it has at least gemmPackedMinSparse
	// multiplications.
	gemmPackedSparsity  = 16
	gemmPackedMinSparse = 1 << 15
	// gemmPackedTriangleSparsity is gemmPackedSparsity for a triangular solve.
	gemmPackedTriangleSparsity = 8
	// gemmPackedSparseWork is the smallest number of multiplications, most of
	// them by zero, for which another worker saves time.
	gemmPackedSparseWork = 1 << 21
	// gemmPackedMinSymmetric is the smallest number of multiplications in a
	// packed symmetric update. A triangle of a small update costs an extra copy.
	gemmPackedMinSymmetric = 1 << 13

	// gemmPackedVectors is the number of vectors that a transposed triangular
	// solve takes at once.
	gemmPackedVectors = 96
	// gemmPackedTriangle is the order up to which triangular solves and
	// products are not split.
	gemmPackedTriangle = 16
	// gemmPackedMinSplit is the smallest number of multiplications in a
	// triangular operation that is split.
	gemmPackedMinSplit = 1 << 13
	// gemmPackedMinBackward is the smallest order of a triangular solve from the
	// last unknown to the first that is split.
	gemmPackedMinBackward = 64
	// gemmPackedDiagonal is the order up to which a triangle of a symmetric
	// update is computed as a full square.
	gemmPackedDiagonal = 48

	// gemmNarrowMinLength is the smallest length of the vectors, and of a
	// block of rows, in a product with few rows or columns.
	gemmNarrowMinLength = 8
	// A product with fewer than gemmNarrowRows rows and a transposed B with at
	// least gemmNarrowMinSize elements takes the rows one at a time.
	gemmNarrowRows    = 8
	gemmNarrowMinSize = 1 << 12
	// gemmNarrowSparseColumns is the number of columns from which the loops
	// that skip zeros are faster for a mostly zero A.
	gemmNarrowSparseColumns = 5
)

// roundUp returns the smallest multiple of m that is at least n.
func roundUp(n, m int) int {
	return (n + m - 1) / m * m
}
