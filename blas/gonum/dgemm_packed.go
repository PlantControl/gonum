// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"sync"
	"sync/atomic"

	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

const dgemmElementSize = 8

// dgemmPackPool holds packing buffers between calls.
var dgemmPackPool = sync.Pool{New: func() any { return new(dgemmPackBuffer) }}

type dgemmPackBuffer struct {
	a, b []float64
	tile []float64

	triangle []float64 // used by dtrianglePacked
	complexA zgemmLeft // used by zgemmPacked
}

// dgemmUsePacked reports whether a product is large enough to repay the packing.
// It is separate from dgemmPacked so that small products avoid a call.
func dgemmUsePacked(aTrans, bTrans bool, m, n, k int) bool {
	return m*n*k >= gemmPackedMinWork && gemm.Float64.MR != 0 &&
		(aTrans || bTrans || m*n*k >= gemmPackedMinPlain) &&
		m >= gemmPackedMinRows && n >= gemm.Float64.Lanes && k >= gemmPackedMinDepth
}

// dgemmPacked computes C += alpha * op(A) * op(B) with the kernels of package
// gemm, and reports whether it did. It copies A and B in blocks that fit in the
// cache, so that the kernels read contiguous memory.
//
// Like the reference loops, dgemmPacked ignores the elements of B that are
// multiplied by a zero alpha*A[i,l], even when they are infinite or NaN. It does
// not pack a mostly zero A, for which the reference loops, which skip the zeros,
// are faster.
func dgemmPacked(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64, workers int) bool {
	shape := gemm.Float64
	if !dgemmUsePacked(aTrans, bTrans, m, n, k) {
		return false
	}
	if !bTrans && m*n*k >= gemmPackedMinSparse {
		if aTrans && dgemmSparse(k, m, a, lda) || !aTrans && dgemmSparse(m, k, a, lda) {
			dgemmSkipZeros(aTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, workers)
			return true
		}
	}
	workers = min(workers, m*n*k/gemmPackedWorkerWork)
	if workers > 1 && m < 2*workers*shape.MR && n > m {
		dgemmPackedColumns(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, workers)
		return true
	}
	block := shape.Blocking(gemm.Caches(), dgemmElementSize, m, n, k)
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	for jc := 0; jc < n; jc += block.Cols {
		cols := min(block.Cols, n-jc)
		for pc := 0; pc < k; pc += block.Depth {
			depth := min(block.Depth, k-pc)
			var bSub []float64
			if bTrans {
				bSub = b[jc*ldb+pc:]
			} else {
				bSub = b[pc*ldb+jc:]
			}
			buf.b = growFloat64(buf.b, depth*roundUp(cols, shape.Lanes))
			dgemmPackB(buf.b, bTrans, cols, depth, bSub, ldb, shape)
			slab := dgemmSlab{
				aTrans: aTrans, bTrans: bTrans,
				m: m, n: cols, k: depth,
				a: a, lda: lda,
				b: bSub, ldb: ldb,
				c: c[jc:], ldc: ldc,
				alpha:  alpha,
				packed: buf.b,
				shape:  shape,
			}
			if aTrans {
				slab.a = a[pc*lda:]
			} else {
				slab.a = a[pc:]
			}
			if workers < 2 {
				for i := 0; i < m; i += block.Rows {
					slab.rows(i, min(block.Rows, m-i), buf)
				}
				continue
			}
			dgemmSlabParallel(slab, block.Rows, workers)
		}
	}
	dgemmPackPool.Put(buf)
	return true
}

// dgemmSparse estimates from a few rows whether less than one in
// gemmPackedSparsity elements of the m×n matrix A is not zero. It reads little
// more than one row of a matrix without zeros.
func dgemmSparse(m, n int, a []float64, lda int) bool {
	rows := min(m, 16)
	limit := rows * n / gemmPackedSparsity
	var count int
	for r := range rows {
		i := (2*r + 1) * m / (2 * rows)
		row := a[i*lda : i*lda+n]
		for len(row) > 0 {
			part := row[:min(len(row), 32)]
			row = row[len(part):]
			for _, v := range part {
				if v != 0 {
					count++
				}
			}
			if count > limit {
				return false
			}
		}
	}
	return true
}

// dgemmSkipZeros computes C += alpha * op(A) * B with the reference loops, which
// skip the zeros of A, and divides the rows of C between workers.
func dgemmSkipZeros(aTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64, workers int) {
	rows := func(i, m int) {
		if aTrans {
			dgemmSerialTransNot(m, n, k, a[i:], lda, b, ldb, c[i*ldc:], ldc, alpha)
		} else {
			dgemmSerialNotNot(m, n, k, a[i*lda:], lda, b, ldb, c[i*ldc:], ldc, alpha)
		}
	}
	workers = min(workers, m, m*n*k/gemmPackedSparseWork)
	if workers < 2 {
		rows(0, m)
		return
	}
	step := (m + workers - 1) / workers
	var wg sync.WaitGroup
	for i := step; i < m; i += step {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rows(i, min(step, m-i))
		}()
	}
	rows(0, step)
	wg.Wait()
}

// dgemmPackedColumns divides the columns of C between workers, for products with
// too few rows to divide.
func dgemmPackedColumns(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64, workers int) {
	nr := gemm.Float64.NR()
	step := roundUp((n+workers-1)/workers, nr)
	var wg sync.WaitGroup
	for j := 0; j < n; j += step {
		bSub := b[j:]
		if bTrans {
			bSub = b[j*ldb:]
		}
		cols := min(step, n-j)
		if j+cols == n {
			dgemmSerial(aTrans, bTrans, m, cols, k, a, lda, bSub, ldb, c[j:], ldc, alpha)
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			dgemmSerial(aTrans, bTrans, m, cols, k, a, lda, bSub, ldb, c[j:], ldc, alpha)
		}()
	}
	wg.Wait()
}

// dgemmSlab is the product of one packed block of B with the matching columns
// of A.
type dgemmSlab struct {
	aTrans, bTrans bool
	m, n, k        int
	a              []float64
	lda            int
	b              []float64
	ldb            int
	c              []float64
	ldc            int
	alpha          float64
	packed         []float64
	shape          gemm.Shape

	// complexA replaces a and alpha if it is not nil.
	complexA *zgemmLeft

	// bFinite caches whether b has only finite elements: 0 if unknown, 1 if
	// so and 2 if not. Workers access it atomically.
	bFinite int32
}

// dgemmSlabParallel divides the rows of C between workers, in blocks of at most
// the given number of rows.
func dgemmSlabParallel(s dgemmSlab, rows, workers int) {
	slab := &s
	step := min(rows, roundUp((s.m+2*workers-1)/(2*workers), s.shape.MR))
	total := (s.m + step - 1) / step
	workers = min(workers, total)
	var next atomic.Int64
	run := func(buf *dgemmPackBuffer) {
		for {
			i := (int(next.Add(1)) - 1) * step
			if i >= slab.m {
				return
			}
			slab.rows(i, min(step, slab.m-i), buf)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for range workers - 1 {
		go func() {
			defer wg.Done()
			buf := dgemmPackPool.Get().(*dgemmPackBuffer)
			run(buf)
			dgemmPackPool.Put(buf)
		}()
	}
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	run(buf)
	dgemmPackPool.Put(buf)
	wg.Wait()
}

// rows updates rows i to i+m of C.
func (s *dgemmSlab) rows(i, m int, buf *dgemmPackBuffer) {
	mr, nr := s.shape.MR, s.shape.NR()
	c := s.c[i*s.ldc:]
	buf.a = growFloat64(buf.a, s.k*roundUp(m, mr))
	if s.complexA != nil {
		s.complexA.pack(buf.a, i, m, s.k/2, mr)
	} else {
		aSub := s.a
		if s.aTrans {
			aSub = aSub[i:]
		} else {
			aSub = aSub[i*s.lda:]
		}
		if dgemmPackA(buf.a, s.aTrans, m, s.k, aSub, s.lda, s.alpha, mr) && !s.finite() {
			dgemmSerialUnpacked(s.aTrans, s.bTrans, m, s.n, s.k, aSub, s.lda, s.b, s.ldb, c, s.ldc, s.alpha)
			return
		}
	}
	buf.tile = growFloat64(buf.tile, mr*nr)
	for j := 0; j < s.n; j += nr {
		cols := min(nr, s.n-j)
		width := roundUp(cols, s.shape.Lanes)
		bp := s.packed[j*s.k : (j+width)*s.k]
		for ir := 0; ir < m; ir += mr {
			ap := buf.a[ir*s.k : (ir+mr)*s.k]
			rows := min(mr, m-ir)
			if rows == mr && cols == width {
				ct := c[ir*s.ldc+j : (ir+mr-1)*s.ldc+j+width]
				gemm.Dkernel(width, s.k, &ap[0], &bp[0], &ct[0], s.ldc)
				continue
			}
			for r := range rows {
				copy(buf.tile[r*width:r*width+cols], c[(ir+r)*s.ldc+j:])
			}
			gemm.Dkernel(width, s.k, &ap[0], &bp[0], &buf.tile[:mr*width][0], width)
			for r := range rows {
				copy(c[(ir+r)*s.ldc+j:(ir+r)*s.ldc+j+cols], buf.tile[r*width:])
			}
		}
	}
}

// finite reports whether the packed block of B has only finite elements.
func (s *dgemmSlab) finite() bool {
	state := atomic.LoadInt32(&s.bFinite)
	if state == 0 {
		var sum float64
		for _, v := range s.packed {
			sum += v * 0
		}
		state = 1
		if sum != 0 {
			state = 2
		}
		atomic.StoreInt32(&s.bFinite, state)
	}
	return state == 1
}

// dgemmPackA copies the m×k matrix alpha*op(A) into panels of mr rows, each
// stored by columns, and reports whether any element is zero. The last panel is
// padded with zeros, which are not reported.
func dgemmPackA(dst []float64, trans bool, m, k int, a []float64, lda int, alpha float64, mr int) (zero bool) {
	for i := 0; i < m; i += mr {
		p := dst[i*k : (i+mr)*k]
		rows := min(mr, m-i)
		if rows < mr {
			clear(p)
		}
		first := 0
		if rows == mr {
			// Slicing checks the bounds for the assembly.
			if trans {
				_ = a[i : (k-1)*lda+i+mr]
				zero = gemm.DpackCols(k, &a[i], lda, &p[0], alpha) || zero
				continue
			}
			_ = a[i*lda : (i+mr-1)*lda+k]
			var z bool
			first, z = gemm.DpackRows(k, &a[i*lda], lda, &p[0], alpha)
			zero = zero || z
		}
		if trans {
			for l := range k {
				d := p[l*mr : l*mr+rows]
				for r, v := range a[l*lda+i : l*lda+i+rows] {
					v *= alpha
					if v == 0 {
						zero = true
					}
					d[r] = v
				}
			}
			continue
		}
		for r := range rows {
			d := p[r:]
			for l := first; l < k; l++ {
				v := alpha * a[(i+r)*lda+l]
				if v == 0 {
					zero = true
				}
				d[l*mr] = v
			}
		}
	}
	return zero
}

// dgemmPackB copies the k×n matrix op(B) into panels of up to NR columns, each
// stored by rows. The width of the last panel is a multiple of Lanes, padded
// with zeros.
func dgemmPackB(dst []float64, trans bool, n, k int, b []float64, ldb int, shape gemm.Shape) {
	nr := shape.NR()
	for j := 0; j < n; j += nr {
		cols := min(nr, n-j)
		width := roundUp(cols, shape.Lanes)
		p := dst[j*k : (j+width)*k]
		if cols < width {
			clear(p)
		}
		if trans {
			for r := range cols {
				d := p[r:]
				for l, v := range b[(j+r)*ldb : (j+r)*ldb+k] {
					d[l*width] = v
				}
			}
			continue
		}
		for l := range k {
			copy(p[l*width:l*width+cols], b[l*ldb+j:])
		}
	}
}

func growFloat64(s []float64, n int) []float64 {
	if cap(s) < n {
		return make([]float64, n)
	}
	return s[:n]
}
