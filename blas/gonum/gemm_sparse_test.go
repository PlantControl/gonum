// Copyright ©2027 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

// sparseSquare returns an n×n matrix in which about one in rate elements beside
// the diagonal is not zero.
func sparseSquare(rnd *rand.Rand, n, ld, rate int) []float64 {
	a := make([]float64, n*ld)
	for i := range n {
		for j := range n {
			if rnd.IntN(rate) == 0 {
				a[i*ld+j] = rnd.Float64() - 0.5
			}
		}
		a[i*ld+i] = 4 + rnd.Float64()
	}
	return a
}

// TestSparseLevel3 tests products with and solves for a mostly zero matrix. The
// zeros must hide infinite elements of B.
func TestSparseLevel3(t *testing.T) {
	impl := Implementation{}
	rnd := rand.New(rand.NewPCG(1, 1))
	for _, n := range []int{33, 70, 200, 330} {
		for _, rate := range []int{5, 30, 1000} {
			lda, vecs := n+2, n-10
			ldb := vecs + 3
			a := sparseSquare(rnd, n, lda, rate)
			a32 := make([]float32, len(a))
			for i, v := range a {
				a32[i] = float32(v)
			}
			for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				for _, ul := range []blas.Uplo{blas.All, blas.Lower, blas.Upper} {
					// op(a) restricted to the triangle.
					at := func(i, j int) float64 {
						if tA != blas.NoTrans {
							i, j = j, i
						}
						if ul == blas.Lower && j > i || ul == blas.Upper && j < i {
							return 0
						}
						return a[i*lda+j]
					}
					x := make([]float64, n*ldb)
					for i := range x {
						x[i] = rnd.Float64() - 0.5
					}
					want := make([]float64, n*ldb)
					for i := range n {
						for l := range n {
							if v := at(i, l); v != 0 {
								for j := range vecs {
									want[i*ldb+j] += v * x[l*ldb+j]
								}
							}
						}
					}
					x32, want32 := make([]float32, len(x)), make([]float32, len(x))
					for i := range x {
						x32[i], want32[i] = float32(x[i]), float32(want[i])
					}
					check := func(name string, got, want float64, eps float64) {
						t.Helper()
						if !(math.Abs(got-want) <= 1000*eps) {
							t.Fatalf("%s: n=%d rate=%d tA=%c ul=%c: got %v, want %v", name, n, rate, tA, ul, got, want)
						}
					}
					if ul != blas.All {
						impl.Dtrsm(blas.Left, ul, tA, blas.NonUnit, n, vecs, 1, a, lda, want, ldb)
						impl.Strsm(blas.Left, ul, tA, blas.NonUnit, n, vecs, 1, a32, lda, want32, ldb)
						for i := range n {
							for j := range vecs {
								check("Dtrsm", want[i*ldb+j], x[i*ldb+j], 0x1p-52)
								check("Strsm", float64(want32[i*ldb+j]), x[i*ldb+j], 0x1p-23)
							}
						}
						continue
					}
					// Row n/2 of B only changes the rows of C for which op(A) has
					// an element in column n/2.
					for j := range vecs {
						x[n/2*ldb+j] = math.Inf(1)
						x32[n/2*ldb+j] = float32(math.Inf(1))
					}
					c, c32 := make([]float64, n*ldb), make([]float32, n*ldb)
					impl.Dgemm(tA, blas.NoTrans, n, vecs, n, 1, a, lda, x, ldb, 0, c, ldb)
					impl.Sgemm(tA, blas.NoTrans, n, vecs, n, 1, a32, lda, x32, ldb, 0, c32, ldb)
					for i := range n {
						inf := at(i, n/2) != 0
						for j := range vecs {
							g, g32 := c[i*ldb+j], float64(c32[i*ldb+j])
							if inf {
								if !math.IsInf(g, 0) || !math.IsInf(g32, 0) {
									t.Fatalf("n=%d rate=%d tA=%c: got %v and %v, want an infinity", n, rate, tA, g, g32)
								}
								continue
							}
							check("Dgemm", g, want[i*ldb+j], 0x1p-52)
							check("Sgemm", g32, want[i*ldb+j], 0x1p-23)
						}
					}
				}
			}
		}
	}
}
