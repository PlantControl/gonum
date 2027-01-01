// Copyright ©2014 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"runtime"
	"sync"
	"sync/atomic"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/f64"
)

// Dgemm performs one of the matrix-matrix operations
//
//	C = alpha * A * B + beta * C
//	C = alpha * Aᵀ * B + beta * C
//	C = alpha * A * Bᵀ + beta * C
//	C = alpha * Aᵀ * Bᵀ + beta * C
//
// where A is an m×k or k×m dense matrix, B is an n×k or k×n dense matrix, C is
// an m×n matrix, and alpha and beta are scalars. tA and tB specify whether A or
// B are transposed.
func (Implementation) Dgemm(tA, tB blas.Transpose, m, n, k int, alpha float64, a []float64, lda int, b []float64, ldb int, beta float64, c []float64, ldc int) {
	switch tA {
	default:
		panic(badTranspose)
	case blas.NoTrans, blas.Trans, blas.ConjTrans:
	}
	switch tB {
	default:
		panic(badTranspose)
	case blas.NoTrans, blas.Trans, blas.ConjTrans:
	}
	if m < 0 {
		panic(mLT0)
	}
	if n < 0 {
		panic(nLT0)
	}
	if k < 0 {
		panic(kLT0)
	}
	aTrans := tA == blas.Trans || tA == blas.ConjTrans
	if aTrans {
		if lda < max(1, m) {
			panic(badLdA)
		}
	} else {
		if lda < max(1, k) {
			panic(badLdA)
		}
	}
	bTrans := tB == blas.Trans || tB == blas.ConjTrans
	if bTrans {
		if ldb < max(1, k) {
			panic(badLdB)
		}
	} else {
		if ldb < max(1, n) {
			panic(badLdB)
		}
	}
	if ldc < max(1, n) {
		panic(badLdC)
	}

	// Quick return if possible.
	if m == 0 || n == 0 {
		return
	}

	// For zero matrix size the following slice length checks are trivially satisfied.
	if aTrans {
		if len(a) < (k-1)*lda+m {
			panic(shortA)
		}
	} else {
		if len(a) < (m-1)*lda+k {
			panic(shortA)
		}
	}
	if bTrans {
		if len(b) < (n-1)*ldb+k {
			panic(shortB)
		}
	} else {
		if len(b) < (k-1)*ldb+n {
			panic(shortB)
		}
	}
	if len(c) < (m-1)*ldc+n {
		panic(shortC)
	}

	// Quick return if possible.
	if (alpha == 0 || k == 0) && beta == 1 {
		return
	}

	// scale c
	if beta != 1 {
		if beta == 0 {
			for i := 0; i < m; i++ {
				ctmp := c[i*ldc : i*ldc+n]
				for j := range ctmp {
					ctmp[j] = 0
				}
			}
		} else {
			for i := 0; i < m; i++ {
				ctmp := c[i*ldc : i*ldc+n]
				for j := range ctmp {
					ctmp[j] *= beta
				}
			}
		}
	}

	if alpha == 0 {
		return
	}
	dgemmParallel(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha)
}

func dgemmParallel(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	// dgemmParallel computes a parallel matrix multiplication by partitioning
	// a and b into sub-blocks, and updating c with the multiplication of the sub-block
	// In all cases,
	// A = [ 	A_11	A_12 ... 	A_1j
	//			A_21	A_22 ...	A_2j
	//				...
	//			A_i1	A_i2 ...	A_ij]
	//
	// and same for B. All of the submatrix sizes are blockSize×blockSize except
	// at the edges.
	//
	// In all cases, there is one dimension for each matrix along which
	// C must be updated sequentially.
	// Cij = \sum_k Aik Bki,	(A * B)
	// Cij = \sum_k Aki Bkj,	(Aᵀ * B)
	// Cij = \sum_k Aik Bjk,	(A * Bᵀ)
	// Cij = \sum_k Aki Bjk,	(Aᵀ * Bᵀ)
	//
	// This code computes one {i, j} block sequentially along the k dimension,
	// and computes all of the {i, j} blocks concurrently. This
	// partitioning allows Cij to be updated in-place without race-conditions.
	// Instead of launching a goroutine for each possible concurrent computation,
	// a number of worker goroutines are created and channels are used to pass
	// available and completed cases.
	//
	// http://alexkr.com/docs/matrixmult.pdf is a good reference on matrix-matrix
	// multiplies, though this code does not copy matrices to attempt to eliminate
	// cache misses.

	if dgemmUseNarrow(aTrans, bTrans, m, n, k) && dgemmNarrow(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, true) {
		return
	}
	workers := dgemmParallelWorkerCount(m, n, k)
	if dgemmUsePacked(aTrans, bTrans, m, n, k) && dgemmPacked(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, workers) {
		return
	}
	if workers == 0 {
		// The matrix multiplication is small in the dimensions where it can be
		// computed concurrently, or too small overall to benefit from parallelism.
		// Just do it in serial.
		dgemmSerialUnpacked(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha)
		return
	}
	dgemmParallelBlockedWorkers(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, workers)
}

// dgemmParallelWorkerCount returns the number of workers to use for an m×k ·
// k×n multiplication, or zero when the serial path is expected to be faster
// (J10 dispatch gate). Two conditions must hold to go parallel: there must be
// enough (m,n) tiles to fan out across (the legacy block-count check), and
// each worker that can actually be occupied must receive enough multiply-add
// work to amortize goroutine fan-out overhead. The legacy gate only counted
// blocks, which over-fired for shapes like m=n=128, k=1 (4 blocks but only
// 16K ops); a flat FLOP cutoff in turn under-fired for shapes like 100³ on
// four workers. The per-worker floor covers both regimes and is calibrated
// for the active kernel family; see dgemmMinParFLOPsPerWorker and
// BenchmarkDgemmCrossover.
func dgemmParallelWorkerCount(m, n, k int) int {
	parBlocks := blocks(m, blockSize) * blocks(n, blockSize)
	if parBlocks < minParBlock {
		return 0
	}
	workers := min(parBlocks, runtime.GOMAXPROCS(0))
	if workers < 2 {
		// Fan-out cannot help when only one worker can run.
		return 0
	}
	if int64(m)*int64(n)*int64(k) < dgemmMinParFLOPsPerWorker()*int64(workers) {
		return 0
	}
	return workers
}

func dgemmMinParFLOPsPerWorker() int64 {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		return minParFLOPsPerWorkerDarwinARM64
	}
	return minParFLOPsPerWorkerDefault
}

// dgemmParallelBlocked forces the blocked parallel Dgemm kernel for tests and
// benchmarks that compare it with the serial path.
func dgemmParallelBlocked(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	parBlocks := blocks(m, blockSize) * blocks(n, blockSize)
	workers := min(parBlocks, runtime.GOMAXPROCS(0))
	dgemmParallelBlockedWorkers(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, workers)
}

func dgemmParallelBlockedWorkers(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64, workers int) {
	job := &dgemmBlockJob{
		aTrans: aTrans, bTrans: bTrans,
		m: m, n: n, k: k,
		a: a, lda: lda,
		b: b, ldb: ldb,
		c: c, ldc: ldc,
		alpha:   alpha,
		blocksN: blocks(n, blockSize),
		total:   blocks(m, blockSize) * blocks(n, blockSize),
	}
	workers = max(1, min(workers, job.total))
	job.wg.Add(workers - 1)
	for range workers - 1 {
		go func() {
			defer job.wg.Done()
			job.run()
		}()
	}
	job.run()
	job.wg.Wait()
}

// dgemmBlockJob is one parallel Dgemm call. Workers, including the caller,
// claim C blocks from next until all are done; each block is computed
// serially along k, so the result does not depend on which worker claims it.
// Sharing one heap job keeps per-call allocations at one plus one closure per
// extra worker, rather than two per block.
type dgemmBlockJob struct {
	aTrans, bTrans bool
	m, n, k        int
	a              []float64
	lda            int
	b              []float64
	ldb            int
	c              []float64
	ldc            int
	alpha          float64
	blocksN, total int
	next           atomic.Int64
	wg             sync.WaitGroup
}

func (job *dgemmBlockJob) run() {
	for {
		t := int(job.next.Add(1)) - 1
		if t >= job.total {
			return
		}
		job.block((t/job.blocksN)*blockSize, (t%job.blocksN)*blockSize)
	}
}

func (job *dgemmBlockJob) block(i, j int) {
	leni := blockSize
	if i+leni > job.m {
		leni = job.m - i
	}
	lenj := blockSize
	if j+lenj > job.n {
		lenj = job.n - j
	}

	cSub := sliceView64(job.c, job.ldc, i, j, leni, lenj)

	// Compute A_ik B_kj for all k
	for k := 0; k < job.k; k += blockSize {
		lenk := blockSize
		if k+lenk > job.k {
			lenk = job.k - k
		}
		var aSub, bSub []float64
		if job.aTrans {
			aSub = sliceView64(job.a, job.lda, k, i, lenk, leni)
		} else {
			aSub = sliceView64(job.a, job.lda, i, k, leni, lenk)
		}
		if job.bTrans {
			bSub = sliceView64(job.b, job.ldb, j, k, lenj, lenk)
		} else {
			bSub = sliceView64(job.b, job.ldb, k, j, lenk, lenj)
		}
		dgemmSerialUnpacked(job.aTrans, job.bTrans, leni, lenj, lenk, aSub, job.lda, bSub, job.ldb, cSub, job.ldc, job.alpha)
	}
}

// dgemmSerial is serial matrix multiply
func dgemmSerial(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	if dgemmUseNarrow(aTrans, bTrans, m, n, k) && dgemmNarrow(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, false) {
		return
	}
	if dgemmUsePacked(aTrans, bTrans, m, n, k) && dgemmPacked(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha, 1) {
		return
	}
	dgemmSerialUnpacked(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha)
}

// dgemmSerialUnpacked is serial matrix multiply without packing.
func dgemmSerialUnpacked(aTrans, bTrans bool, m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	if useGEMMSIMD && dgemmSerialSIMD(aTrans, bTrans, m, n, k, a, lda, b, ldb, c, ldc, alpha) {
		return
	}
	switch {
	case !aTrans && !bTrans:
		dgemmSerialNotNot(m, n, k, a, lda, b, ldb, c, ldc, alpha)
		return
	case aTrans && !bTrans:
		dgemmSerialTransNot(m, n, k, a, lda, b, ldb, c, ldc, alpha)
		return
	case !aTrans && bTrans:
		dgemmSerialNotTrans(m, n, k, a, lda, b, ldb, c, ldc, alpha)
		return
	case aTrans && bTrans:
		dgemmSerialTransTrans(m, n, k, a, lda, b, ldb, c, ldc, alpha)
		return
	default:
		panic("unreachable")
	}
}

// dgemmSerial where neither a nor b are transposed
func dgemmSerialNotNot(m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	// This style is used instead of the literal [i*stride +j]) is used because
	// approximately 5 times faster as of go 1.3.
	for i := 0; i < m; i++ {
		ctmp := c[i*ldc : i*ldc+n]
		for l, v := range a[i*lda : i*lda+k] {
			tmp := alpha * v
			if tmp != 0 {
				f64.AxpyUnitary(tmp, b[l*ldb:l*ldb+n], ctmp)
			}
		}
	}
}

// dgemmSerial where neither a is transposed and b is not
func dgemmSerialTransNot(m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	// This style is used instead of the literal [i*stride +j]) is used because
	// approximately 5 times faster as of go 1.3.
	for l := 0; l < k; l++ {
		btmp := b[l*ldb : l*ldb+n]
		for i, v := range a[l*lda : l*lda+m] {
			tmp := alpha * v
			if tmp != 0 {
				ctmp := c[i*ldc : i*ldc+n]
				f64.AxpyUnitary(tmp, btmp, ctmp)
			}
		}
	}
}

// dgemmSerial where neither a is not transposed and b is
func dgemmSerialNotTrans(m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	// This style is used instead of the literal [i*stride +j]) is used because
	// approximately 5 times faster as of go 1.3.
	for i := 0; i < m; i++ {
		atmp := a[i*lda : i*lda+k]
		ctmp := c[i*ldc : i*ldc+n]
		for j := 0; j < n; j++ {
			ctmp[j] += alpha * f64.DotUnitary(atmp, b[j*ldb:j*ldb+k])
		}
	}
}

// dgemmSerial where both are transposed
func dgemmSerialTransTrans(m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, alpha float64) {
	// This style is used instead of the literal [i*stride +j]) is used because
	// approximately 5 times faster as of go 1.3.
	for l := 0; l < k; l++ {
		for i, v := range a[l*lda : l*lda+m] {
			tmp := alpha * v
			if tmp != 0 {
				ctmp := c[i*ldc : i*ldc+n]
				f64.AxpyInc(tmp, b[l:], ctmp, uintptr(n), uintptr(ldb), 1, 0, 0)
			}
		}
	}
}

func sliceView64(a []float64, lda, i, j, r, c int) []float64 {
	return a[i*lda+j : (i+r-1)*lda+j+c]
}
