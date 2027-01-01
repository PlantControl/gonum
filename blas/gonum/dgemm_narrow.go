// Copyright ©2027 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"runtime"
	"sync"

	"plantcontrol.org/v1/gonum/internal/asm/f64"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// dgemmUseNarrow reports whether dgemmNarrow computes a product. It is separate
// so that other products avoid a call.
func dgemmUseNarrow(aTrans, bTrans bool, m, n, k int) bool {
	return k >= gemmNarrowMinLength && (dgemmNarrowColumns(aTrans, bTrans, m, n) ||
		bTrans && m < gemmNarrowRows && n*k >= gemmNarrowMinSize && (aTrans || m >= gemmPackedMinRows) && gemm.Float64.MR != 0)
}

// dgemmNarrowColumns reports whether C has few columns. If only B is transposed,
// the loops with dot products are as fast as dgemmNarrow.
func dgemmNarrowColumns(aTrans, bTrans bool, m, n int) bool {
	return n < gemm.Float64.Lanes && m >= gemmNarrowMinLength && (aTrans || !bTrans)
}

// dgemmNarrow computes C += alpha * op(A) * op(B) for a C with few columns or
// few rows, and reports whether it did. It multiplies the large matrix by one
// vector at a time, because packing it would take longer than the product. Like
// dgemmPacked, it leaves a mostly zero A to the reference loops.
func dgemmNarrow(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64, parallel bool) bool {
	p := dgemmNarrowProduct{alpha: alpha, k: k, c: c}
	if dgemmNarrowColumns(aTrans, bTrans, m, n) {
		if n >= gemmNarrowSparseColumns && m*n*k >= gemmPackedMinSparse &&
			(aTrans && dgemmSparse(k, m, a, lda) || !aTrans && dgemmSparse(m, k, a, lda)) {
			return false
		}
		// Each column of C is op(A) times a column of op(B).
		p.g, p.ldg, p.trans = a, lda, aTrans
		p.x, p.ldx, p.xCols = b, ldb, !bTrans
		p.length, p.vecs = m, n
		p.incC, p.ldc = ldc, 1
	} else {
		// Each row of C is op(B)ᵀ times a row of op(A).
		p.g, p.ldg, p.trans = b, ldb, !bTrans
		p.x, p.ldx, p.xCols = a, lda, aTrans
		p.length, p.vecs = n, m
		p.incC, p.ldc = 1, ldc
		p.byRow = true
	}
	if parallel {
		workers := min(runtime.GOMAXPROCS(0), m*n*k/gemmPackedWorkerWork)
		if workers > 1 {
			p.parallel(workers)
			return true
		}
	}
	p.compute(0, p.length)
	return true
}

// dgemmNarrowProduct is the product of a large matrix G with a few vectors. It
// adds op(G) * alpha * x_v to the vector v of C.
type dgemmNarrowProduct struct {
	alpha float64
	k     int

	// G has k columns, or k rows if it is transposed.
	g     []float64
	ldg   int
	trans bool

	// The vectors x_v are the columns or the rows of x.
	x     []float64
	ldx   int
	xCols bool

	// Element i of vector v of C is c[i*incC+v*ldc].
	c            []float64
	incC, ldc    int
	length, vecs int

	byRow bool // The vectors of C are its rows.
}

// parallel divides the elements of the vectors of C between workers.
// It has a value receiver so that a serial product does not allocate memory.
func (p dgemmNarrowProduct) parallel(workers int) {
	step := roundUp((p.length+workers-1)/workers, 8)
	var wg sync.WaitGroup
	for i := step; i < p.length; i += step {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p.compute(i, min(step, p.length-i))
		}()
	}
	p.compute(0, min(step, p.length))
	wg.Wait()
}

// compute updates elements first to first+n of the vectors of C.
func (p *dgemmNarrowProduct) compute(first, n int) {
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	buf.b = growFloat64(buf.b, p.vecs*p.k)
	exact := p.scaled(buf.b)

	// The vectors take turns with a block of rows of G that fits in the cache.
	rows, width := n, p.k
	if p.trans {
		rows, width = p.k, n
	}
	block := rows
	if p.vecs > 1 {
		block = max(gemm.Caches().L2/2/(dgemmElementSize*width)&^7, gemmNarrowMinLength)
	}
	buf.a = growFloat64(buf.a, n)
	for r := 0; r < rows; r += block {
		nr := min(block, rows-r)
		for v := range p.vecs {
			x := buf.b[v*p.k : (v+1)*p.k]
			if p.trans {
				y := buf.a[:n]
				if exact {
					f64.GemvT(uintptr(nr), uintptr(n), 1, p.g[r*p.ldg+first:], uintptr(p.ldg), x[r:], 1, 0, y, 1)
				}
				if !exact || !p.add(y, v, first) {
					p.reference(v, first, n, r, nr)
				}
				continue
			}
			y := buf.a[:nr]
			if exact {
				f64.GemvN(uintptr(nr), uintptr(p.k), 1, p.g[(first+r)*p.ldg:], uintptr(p.ldg), x, 1, 0, y, 1)
			}
			if !exact || !p.add(y, v, first+r) {
				p.reference(v, first+r, nr, 0, p.k)
			}
		}
	}
	dgemmPackPool.Put(buf)
}

// scaled stores the vectors alpha * x_v in dst, one after the other. It returns
// false if the scaling could lose digits of a small element that the reference
// loops, which scale the elements of A, keep.
func (p *dgemmNarrowProduct) scaled(dst []float64) bool {
	const minNormal = 0x1p-1022
	k := p.k
	if p.xCols {
		for l := range k {
			for v, e := range p.x[l*p.ldx : l*p.ldx+p.vecs] {
				dst[v*k+l] = p.alpha * e
			}
		}
	} else {
		for v := range p.vecs {
			d := dst[v*k : (v+1)*k]
			for l, e := range p.x[v*p.ldx : v*p.ldx+k] {
				d[l] = p.alpha * e
			}
		}
	}
	if p.alpha == 1 || p.alpha == -1 || p.byRow {
		return true
	}
	for v := range p.vecs {
		for l, e := range dst[v*k : (v+1)*k] {
			if math.Abs(e) < minNormal {
				i := v*p.ldx + l
				if p.xCols {
					i = l*p.ldx + v
				}
				if p.x[i] != 0 {
					return false
				}
			}
		}
	}
	return true
}

// add adds y to the elements of vector v of C from first on. It returns false
// and changes nothing if an element of y is not finite: an overflow, or a zero
// of A times an infinite or NaN element of B, which the reference loops ignore.
func (p *dgemmNarrowProduct) add(y []float64, v, first int) bool {
	var sum float64
	for _, e := range y {
		sum += e * 0
	}
	if sum != 0 {
		return false
	}
	if p.incC == 1 {
		f64.AxpyUnitary(1, y, p.c[v*p.ldc+first:])
		return true
	}
	c := p.c[first*p.incC+v*p.ldc:]
	for i, e := range y {
		c[i*p.incC] += e
	}
	return true
}

// reference computes elements first to first+n of vector v of C with the
// reference loops, from the terms l to l+k of the products.
func (p *dgemmNarrowProduct) reference(v, first, n, l, k int) {
	var g, x []float64
	if p.trans {
		g = p.g[l*p.ldg+first:]
	} else {
		g = p.g[first*p.ldg+l:]
	}
	if p.xCols {
		x = p.x[l*p.ldx+v:]
	} else {
		x = p.x[v*p.ldx+l:]
	}
	c := p.c[first*p.incC+v*p.ldc:]
	if p.byRow {
		// C has few rows: x is a row of op(A) and G is B.
		dgemmSerialUnpacked(p.xCols, !p.trans, 1, n, k, x, p.ldx, g, p.ldg, c, max(p.ldc, n), p.alpha)
		return
	}
	dgemmSerialUnpacked(p.trans, !p.xCols, n, 1, k, g, p.ldg, x, p.ldx, c, p.incC, p.alpha)
}
