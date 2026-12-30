// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package gemm provides the register-blocked kernels of packed matrix
// multiplication. A kernel adds the product of a packed MR×k panel of A and a
// packed k×nr panel of B to an MR×nr tile of C, where nr is a multiple of the
// vector length. Element l of row i of the A panel is a[l*MR+i] and element j
// of row l of the B panel is b[l*nr+j]. C is row-major.
//
// The kernels load C first and then add the k products in order, so that
// partial sums leave the floating-point range only if those of the reference
// loop do, except for the effect of fused operations.
//
// The panel layout follows K. Goto and R. A. van de Geijn, Anatomy of
// high-performance matrix multiplication, ACM Trans. Math. Softw. 34(3), 2008,
// https://doi.org/10.1145/1356052.1356053.
package gemm

// Shape describes the kernels for one element type.
type Shape struct {
	// MR is the number of rows in a tile. It is zero if there are no kernels
	// for this CPU or build.
	MR int
	// Lanes is the vector length. Tiles have Lanes, 2*Lanes or 3*Lanes columns.
	Lanes int
}

// NR returns the number of columns of the widest tile.
func (s Shape) NR() int { return 3 * s.Lanes }
