// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gemm

import "sync"

// Cache holds the sizes in bytes of the data caches that one core can use.
type Cache struct {
	L1, L2 int
	// L3 is zero if there is no third level.
	L3 int
}

// Caches returns the cache sizes of this machine. Sizes that cannot be found
// have typical values.
var Caches = sync.OnceValue(func() Cache {
	c := detectCaches()
	if c.L1 <= 0 {
		c.L1 = 32 << 10
	}
	if c.L2 <= 0 {
		c.L2 = 512 << 10
		c.L3 = max(c.L3, 8<<20)
	}
	return c
})

// Block holds the sizes of the blocks in which a product is computed.
type Block struct {
	Rows  int // rows of A packed at once, a multiple of MR
	Depth int // columns of A and rows of B packed at once
	Cols  int // columns of B packed at once, a multiple of NR
}

// Limits of the block sizes. The upper limits keep the packing buffers small,
// because larger blocks gain nothing. A block of B that is less deep than
// minDepth loads and stores C too often.
const (
	minDepth      = 192
	maxDepth      = 512
	minRows       = 32
	maxRows       = 384
	maxCols       = 6144
	maxPackedSize = 4 << 20
)

// Blocking returns the block sizes for an m×n product with inner dimension k
// and elements of size bytes. All dimensions must be positive.
//
// A panel of B fills the L1 cache, a block of A half of the L2 cache and a
// block of B a quarter of the last cache, following T. M. Low et al.,
// Analytical modeling is enough for high-performance BLIS, ACM Trans. Math.
// Softw. 43(2), 2016, https://doi.org/10.1145/2925987. A dimension that needs
// several blocks is divided evenly, so that no block is too thin to repay the
// packing.
func (s Shape) Blocking(c Cache, size, m, n, k int) Block {
	nr := s.NR()
	var b Block
	b.Depth = divide(k, min(max(c.L1/(nr*size), minDepth), maxDepth), 8)
	b.Rows = divide(m, min(max(c.L2/2/(b.Depth*size), minRows), maxRows), s.MR)
	last := max(c.L2, c.L3)
	b.Cols = divide(n, min(max(min(last/4, maxPackedSize)/(b.Depth*size), 8*nr), maxCols), nr)
	return b
}

// divide returns the size of the blocks when total elements are divided evenly
// into blocks of about limit elements or fewer. It is a multiple of unit.
func divide(total, limit, unit int) int {
	limit = max(limit/unit, 1) * unit
	parts := (total + limit - 1) / limit
	each := (total + parts - 1) / parts
	return (each + unit - 1) / unit * unit
}
