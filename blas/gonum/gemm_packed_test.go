// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

type packedFloat interface{ float32 | float64 }

// packedLevel3 holds the routines of one precision that have packed paths.
type packedLevel3[T packedFloat] struct {
	shape *gemm.Shape
	tol   float64

	gemm  func(tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int)
	syrk  func(ul blas.Uplo, tA blas.Transpose, n, k int, alpha T, a []T, lda int, beta T, c []T, ldc int)
	syr2k func(ul blas.Uplo, tA blas.Transpose, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int)
	trsm  func(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha T, a []T, lda int, b []T, ldb int)
	trmm  func(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha T, a []T, lda int, b []T, ldb int)
}

func TestPackedFloat64(t *testing.T) {
	impl := Implementation{}
	testPackedLevel3(t, packedLevel3[float64]{&gemm.Float64, 1e-13, impl.Dgemm, impl.Dsyrk, impl.Dsyr2k, impl.Dtrsm, impl.Dtrmm})
}

func TestPackedFloat32(t *testing.T) {
	impl := Implementation{}
	testPackedLevel3(t, packedLevel3[float32]{&gemm.Float32, 1e-5, impl.Sgemm, impl.Ssyrk, impl.Ssyr2k, impl.Strsm, impl.Strmm})
}

func testPackedLevel3[T packedFloat](t *testing.T, l packedLevel3[T]) {
	if l.shape.MR == 0 {
		t.Skip("no packed kernels")
	}
	t.Run("Gemm", func(t *testing.T) { testPackedGemm(t, l) })
	t.Run("GemmNonFinite", func(t *testing.T) { testPackedGemmNonFinite(t, l) })
	t.Run("Symmetric", func(t *testing.T) { testPackedSymmetric(t, l) })
	t.Run("Triangular", func(t *testing.T) { testPackedTriangular(t, l) })
	t.Run("TriangularGrowth", func(t *testing.T) { testPackedTriangularGrowth(t, l) })
}

// checkPacked runs f with and without the packed kernels on copies of c, and
// compares the results including the padding between rows. The largest allowed
// difference is relative to the largest element; zero requires equality.
func checkPacked[T packedFloat](t *testing.T, shape *gemm.Shape, tol float64, name string, c []T, f func(c []T)) {
	t.Helper()
	got := append([]T(nil), c...)
	f(got)
	want := append([]T(nil), c...)
	saved := *shape
	*shape = gemm.Shape{}
	f(want)
	*shape = saved
	var largest float64
	for _, v := range want {
		if x := math.Abs(float64(v)); x <= math.MaxFloat64 {
			largest = max(largest, x)
		}
	}
	for i, v := range got {
		x, y := float64(v), float64(want[i])
		if x == y || math.IsNaN(x) && math.IsNaN(y) || math.Abs(x-y) <= tol*largest {
			continue
		}
		t.Errorf("%s: element %d is %v, want %v", name, i, x, y)
		return
	}
}

// packedInts returns small integers, for which sums of products are exact.
func packedInts[T packedFloat](rnd *rand.Rand, n int) []T {
	s := make([]T, n)
	for i := range s {
		s[i] = T(rnd.IntN(9) - 4)
	}
	return s
}

func testPackedGemm[T packedFloat](t *testing.T, l packedLevel3[T]) {
	rnd := rand.New(rand.NewPCG(1, 1))
	size := 8
	if any(T(0)) == any(float32(0)) {
		size = 4
	}
	largest := l.shape.Blocking(gemm.Caches(), size, 1<<20, 1<<20, 1<<20)
	shallow := l.shape.Blocking(gemm.Caches(), size, 1, 1<<20, 8)
	sizes := [][3]int{
		{largest.Rows - 1, 50, 20}, {largest.Rows + 1, 50, 20}, {2*largest.Rows + 5, 33, 64},
		{20, 50, largest.Depth}, {20, 50, largest.Depth + 1}, {97, 70, 2*largest.Depth + 3},
		{9, shallow.Cols - 1, 8}, {9, shallow.Cols + 1, 8}, {9, 5000, 40}, {300, 200, 150},
	}
	for range 150 {
		sizes = append(sizes, [3]int{1 + rnd.IntN(70), 1 + rnd.IntN(110), 1 + rnd.IntN(70)})
	}
	for _, procs := range []int{1, 4} {
		prev := runtime.GOMAXPROCS(procs)
		for _, size := range sizes {
			m, n, k := size[0], size[1], size[2]
			for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				for _, tB := range []blas.Transpose{blas.NoTrans, blas.Trans} {
					ra, ca, rb, cb := m, k, k, n
					if tA == blas.Trans {
						ra, ca = k, m
					}
					if tB == blas.Trans {
						rb, cb = n, k
					}
					lda, ldb, ldc := ca+rnd.IntN(4), cb+rnd.IntN(4), n+rnd.IntN(4)
					a, b := packedInts[T](rnd, (ra-1)*lda+ca), packedInts[T](rnd, (rb-1)*ldb+cb)
					name := fmt.Sprintf("procs=%d,tA=%c,tB=%c,m=%d,n=%d,k=%d", procs, tA, tB, m, n, k)
					checkPacked(t, l.shape, 0, name, packedInts[T](rnd, (m-1)*ldc+n), func(c []T) {
						l.gemm(tA, tB, m, n, k, 2, a, lda, b, ldb, -1, c, ldc)
					})
				}
			}
		}
		runtime.GOMAXPROCS(prev)
	}
}

// testPackedGemmNonFinite checks that zeros in A hide the infinities and NaNs of
// B in the same way with and without packing.
func testPackedGemmNonFinite[T packedFloat](t *testing.T, l packedLevel3[T]) {
	rnd := rand.New(rand.NewPCG(2, 1))
	const n = 60
	for trial := range 40 {
		a, b := packedInts[T](rnd, n*n), packedInts[T](rnd, n*n)
		if trial%2 == 0 {
			for i := range a {
				if a[i] == 0 {
					a[i] = 1
				}
			}
		}
		for range 3 {
			b[rnd.IntN(n*n)] = T(math.Inf(1 - 2*rnd.IntN(2)))
			b[rnd.IntN(n*n)] = T(math.NaN())
		}
		for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans} {
			for _, tB := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				name := fmt.Sprintf("trial=%d,tA=%c,tB=%c", trial, tA, tB)
				checkPacked(t, l.shape, 0, name, packedInts[T](rnd, n*n), func(c []T) {
					l.gemm(tA, tB, n, n, n, 1, a, n, b, n, 1, c, n)
				})
			}
		}
	}
}

func testPackedSymmetric[T packedFloat](t *testing.T, l packedLevel3[T]) {
	rnd := rand.New(rand.NewPCG(3, 1))
	for _, n := range []int{7, 8, 16, 17, 47, 48, 49, 72, 73, 96, 97, 150} {
		for _, k := range []int{3, 4, 16, 65} {
			for _, ul := range []blas.Uplo{blas.Upper, blas.Lower} {
				for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans} {
					ra, ca := n, k
					if tA == blas.Trans {
						ra, ca = k, n
					}
					lda, ldb, ldc := ca+rnd.IntN(4), ca+rnd.IntN(4), n+rnd.IntN(4)
					a, b := packedInts[T](rnd, (ra-1)*lda+ca), packedInts[T](rnd, (ra-1)*ldb+ca)
					for _, beta := range []T{0, 1, -2} {
						name := fmt.Sprintf("ul=%c,tA=%c,n=%d,k=%d,beta=%v", ul, tA, n, k, beta)
						checkPacked(t, l.shape, 0, "syrk,"+name, packedInts[T](rnd, (n-1)*ldc+n), func(c []T) {
							l.syrk(ul, tA, n, k, 2, a, lda, beta, c, ldc)
						})
						checkPacked(t, l.shape, 0, "syr2k,"+name, packedInts[T](rnd, (n-1)*ldc+n), func(c []T) {
							l.syr2k(ul, tA, n, k, 2, a, lda, b, ldb, beta, c, ldc)
						})
					}
				}
			}
		}
	}
}

func testPackedTriangular[T packedFloat](t *testing.T, l packedLevel3[T]) {
	rnd := rand.New(rand.NewPCG(4, 1))
	for _, k := range []int{1, 2, 7, 15, 16, 17, 24, 33, 64, 65, 130} {
		for _, vecs := range []int{1, 7, 8, 16, 31, 32, 95, 97, 200} {
			for i := range 16 {
				s, ul, tA, d := blas.Left, blas.Upper, blas.NoTrans, blas.NonUnit
				m, n := k, vecs
				if i&1 != 0 {
					s = blas.Right
					m, n = vecs, k
				}
				if i&2 != 0 {
					ul = blas.Lower
				}
				if i&4 != 0 {
					tA = blas.Trans
				}
				if i&8 != 0 {
					d = blas.Unit
				}
				lda, ldb := k+rnd.IntN(4), n+rnd.IntN(4)
				a := packedInts[T](rnd, (k-1)*lda+k)
				name := fmt.Sprintf("side=%c,ul=%c,tA=%c,diag=%c,m=%d,n=%d", s, ul, tA, d, m, n)
				checkPacked(t, l.shape, 0, "trmm,"+name, packedInts[T](rnd, (m-1)*ldb+n), func(b []T) {
					l.trmm(s, ul, tA, d, m, n, 2, a, lda, b, ldb)
				})
				for i := range a {
					a[i] /= T(4 * k)
				}
				for i := range k {
					a[i*lda+i] = T(1 + rnd.IntN(3))
				}
				checkPacked(t, l.shape, l.tol, "trsm,"+name, packedInts[T](rnd, (m-1)*ldb+n), func(b []T) {
					l.trsm(s, ul, tA, d, m, n, 2, a, lda, b, ldb)
				})
			}
		}
	}
}

func TestDgemmSparse(t *testing.T) {
	const m, n, lda = 200, 120, 130
	for _, test := range []struct {
		name    string
		nonzero func(i, j int) bool
		want    bool
	}{
		{"dense", func(i, j int) bool { return true }, false},
		{"zero", func(i, j int) bool { return false }, true},
		{"diagonal", func(i, j int) bool { return i == j }, true},
		{"companion", func(i, j int) bool { return i == 0 || i == j+1 }, true},
		{"one dense column", func(i, j int) bool { return j == 0 }, true},
		{"triangle", func(i, j int) bool { return i <= j }, false},
		{"one in eight", func(i, j int) bool { return (i+j)%8 == 0 }, false},
	} {
		a := make([]float64, (m-1)*lda+n)
		for i := range a {
			if j := i % lda; j >= n || test.nonzero(i/lda, j) {
				a[i] = 1
			}
		}
		if got := dgemmSparse(m, n, a, lda); got != test.want {
			t.Errorf("%v: got %v, want %v", test.name, got, test.want)
		}
		x := rand.New(rand.NewPCG(1, 1))
		b := make([]float64, n*m)
		for i := range b {
			b[i] = float64(x.IntN(9) - 4)
		}
		got, want := make([]float64, m*m), make([]float64, m*m)
		Implementation{}.Dgemm(blas.NoTrans, blas.NoTrans, m, m, n, 1, a, lda, b, m, 0, got, m)
		for i := range m {
			for l := range n {
				for j := range m {
					want[i*m+j] += a[i*lda+l] * b[l*m+j]
				}
			}
		}
		if !slices.Equal(got, want) {
			t.Errorf("%v: unexpected product", test.name)
		}
	}
}

// testPackedTriangularGrowth checks that solutions that grow until they leave
// the floating-point range do so in the same places with and without packing.
func testPackedTriangularGrowth[T packedFloat](t *testing.T, l packedLevel3[T]) {
	rnd := rand.New(rand.NewPCG(5, 1))
	largest := 0x1p1000
	if l.tol > 1e-10 {
		largest = 0x1p120
	}
	for _, k := range []int{33, 70, 130} {
		const vecs = 40
		for i := range 8 {
			s, ul, tA := blas.Left, blas.Upper, blas.NoTrans
			m, n := k, vecs
			if i&1 != 0 {
				s = blas.Right
				m, n = vecs, k
			}
			if i&2 != 0 {
				ul = blas.Lower
			}
			if i&4 != 0 {
				tA = blas.Trans
			}
			// The pivot at small makes the later unknowns huge, or infinite
			// for a zero pivot.
			for _, small := range []int{0, 5, k / 2, k - 6, k - 1} {
				for _, pivot := range []float64{1 / largest, 0} {
					a := packedInts[T](rnd, k*k)
					for i := range a {
						a[i] /= T(4 * k)
					}
					for i := range k {
						a[i*k+i] = 1
					}
					a[small*k+small] = T(pivot)
					name := fmt.Sprintf("side=%c,ul=%c,tA=%c,k=%d,small=%d,pivot=%g", s, ul, tA, k, small, pivot)
					b := packedInts[T](rnd, m*n)
					checkPacked(t, l.shape, l.tol, name, b, func(b []T) {
						l.trsm(s, ul, tA, blas.NonUnit, m, n, 1, a, k, b, n)
					})
				}
			}
		}
	}
}
