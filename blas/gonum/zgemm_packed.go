// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"sync"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/c128"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// zgemmPacked computes C += alpha * op(A) * op(B) with the real kernels of
// package gemm, and reports whether it did.
//
// A row of C stores the real and imaginary parts of its elements in turn, so the
// complex product is the real product
//
//	[Re(A) Im(A)] * [ Re(B) Im(B)]
//	                [-Im(B) Re(B)]
//
// with the columns and rows for one element next to each other. This is a
// row-major form of the 1m method of F. G. Van Zee, Implementing high-performance
// complex matrix multiplication via the 1m method, SIAM J. Sci. Comput. 42(5),
// 2020, https://doi.org/10.1137/19M1282040.
func zgemmPacked(tA, tB blas.Transpose, m, n, k int, alpha complex128, a []complex128, lda int, b []complex128, ldb int, c []complex128, ldc int) bool {
	if !dgemmUsePacked(false, false, m, 2*n, 2*k) {
		return false
	}
	workers := min(dgemmParallelWorkerCount(m, 2*n, 2*k), 4*m*n*k/gemmPackedWorkerWork)
	zgemmPackedWorkers(tA, tB, m, n, k, alpha, a, lda, b, ldb, c, ldc, workers)
	return true
}

func zgemmPackedWorkers(tA, tB blas.Transpose, m, n, k int, alpha complex128, a []complex128, lda int, b []complex128, ldb int, c []complex128, ldc int, workers int) {
	shape := gemm.Float64
	if workers > 1 && m < 2*workers*shape.MR && n > m {
		// There are too few rows to divide.
		step := roundUp((n+workers-1)/workers, shape.NR())
		var wg sync.WaitGroup
		for j := 0; j < n; j += step {
			var bSub []complex128
			if tB == blas.NoTrans {
				bSub = b[j:]
			} else {
				bSub = b[j*ldb:]
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				zgemmPackedWorkers(tA, tB, m, min(step, n-j), k, alpha, a, lda, bSub, ldb, c[j:], ldc, 1)
			}()
		}
		wg.Wait()
		return
	}
	block := shape.Blocking(gemm.Caches(), dgemmElementSize, m, 2*n, 2*k)
	colStep, depthStep := block.Cols/2, block.Depth/2
	cReal := realView128(c)
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	for jc := 0; jc < n; jc += colStep {
		cols := min(colStep, n-jc)
		for pc := 0; pc < k; pc += depthStep {
			depth := min(depthStep, k-pc)
			var aSub, bSub []complex128
			if tA == blas.NoTrans {
				aSub = a[pc:]
			} else {
				aSub = a[pc*lda:]
			}
			if tB == blas.NoTrans {
				bSub = b[pc*ldb+jc:]
			} else {
				bSub = b[jc*ldb+pc:]
			}
			buf.b = growFloat64(buf.b, 2*depth*roundUp(2*cols, shape.Lanes))
			zgemmPackB(buf.b, tB, cols, depth, alpha, bSub, ldb, shape)
			buf.complexA = zgemmLeft{trans: tA, a: aSub, lda: lda}
			slab := dgemmSlab{
				m: m, n: 2 * cols, k: 2 * depth,
				c: cReal[2*jc:], ldc: 2 * ldc,
				complexA: &buf.complexA,
				packed:   buf.b,
				shape:    shape,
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
	buf.complexA = zgemmLeft{}
	dgemmPackPool.Put(buf)
}

// zgemmLeft is the left matrix op(A) of a complex product.
type zgemmLeft struct {
	trans blas.Transpose
	a     []complex128
	lda   int
}

// pack copies k columns of rows i to i+m of op(A) into panels of mr rows, as
// dgemmPackA does with the real and imaginary parts as separate columns.
func (z *zgemmLeft) pack(dst []float64, i, m, k, mr int) {
	if z.trans == blas.NoTrans {
		dgemmPackA(dst, false, m, 2*k, realView128(z.a[i*z.lda:]), 2*z.lda, 1, mr)
		return
	}
	sign := float64(1)
	if z.trans == blas.ConjTrans {
		sign = -1
	}
	for ir := 0; ir < m; ir += mr {
		p := dst[2*ir*k : 2*(ir+mr)*k]
		rows := min(mr, m-ir)
		if rows < mr {
			clear(p)
		}
		for l := range k {
			re, im := p[2*l*mr:][:rows], p[(2*l+1)*mr:][:rows]
			for r, v := range z.a[l*z.lda+i+ir:][:rows] {
				re[r] = real(v)
				im[r] = sign * imag(v)
			}
		}
	}
}

// zgemmPackB copies the k×n matrix alpha*op(B) into panels, as dgemmPackB does
// with a 2k×2n matrix that has the elements [Re Im; -Im Re] for each element.
func zgemmPackB(dst []float64, tB blas.Transpose, n, k int, alpha complex128, b []complex128, ldb int, shape gemm.Shape) {
	nr := shape.NR()
	for j := 0; j < 2*n; j += nr {
		cols := min(nr, 2*n-j)
		width := roundUp(cols, shape.Lanes)
		p := dst[2*j*k : 2*(j+width)*k]
		if cols < width {
			clear(p)
		}
		if tB == blas.NoTrans {
			z := complexView128(p)
			for l := range k {
				c128.ScalUnitaryPairTo(z[l*width:], z[l*width+width/2:], alpha, b[l*ldb+j/2:][:cols/2])
			}
			continue
		}
		for r := range cols / 2 {
			for l, v := range b[(j/2+r)*ldb:][:k] {
				if tB == blas.ConjTrans {
					v = complex(real(v), -imag(v))
				}
				if alpha != 1 {
					v *= alpha
				}
				q := p[2*l*width+2*r:]
				q[0], q[1] = real(v), imag(v)
				q[width], q[width+1] = -imag(v), real(v)
			}
		}
	}
}
