// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

type packedComplex interface{ complex64 | complex128 }

func TestPackedZgemm(t *testing.T) { testPackedComplexGemm(t, Implementation{}.Zgemm) }
func TestPackedCgemm(t *testing.T) { testPackedComplexGemm(t, Implementation{}.Cgemm) }

func TestPackedZtrsm(t *testing.T) {
	testPackedComplexTrsm(t, &gemm.Float64, 1e-12, 1e-300, 1e200, Implementation{}.Ztrsm)
}

func TestPackedCtrsm(t *testing.T) {
	testPackedComplexTrsm(t, &gemm.Float32, 1e-4, 1e-36, 1e25, Implementation{}.Ctrsm)
}

// complexInts returns small integers, for which sums of products are exact.
func complexInts[T packedComplex](rnd *rand.Rand, n int) []T {
	s := make([]T, n)
	for i := range s {
		s[i] = T(complex(float64(rnd.IntN(9)-4), float64(rnd.IntN(9)-4)))
	}
	return s
}

func testPackedComplexGemm[T packedComplex](t *testing.T, zgemm func(tA, tB blas.Transpose, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int)) {
	rnd := rand.New(rand.NewPCG(1, 1))
	sizes := [][3]int{{130, 90, 300}, {5, 700, 40}, {400, 20, 30}, {9, 4000, 5}}
	for range 100 {
		sizes = append(sizes, [3]int{1 + rnd.IntN(40), 1 + rnd.IntN(40), 1 + rnd.IntN(40)})
	}
	for range 100 {
		sizes = append(sizes, [3]int{1 + rnd.IntN(10), 1 + rnd.IntN(10), 1 + rnd.IntN(10)})
	}
	conj := func(v T) T { return T(cmplx.Conj(complex128(v))) }
	// rows returns op(A) by rows.
	rows := func(tA blas.Transpose, m, n int, a []T, lda int) []T {
		s := make([]T, 0, m*n)
		for i := range m {
			for j := range n {
				switch tA {
				case blas.NoTrans:
					s = append(s, a[i*lda+j])
				case blas.Trans:
					s = append(s, a[j*lda+i])
				default:
					s = append(s, conj(a[j*lda+i]))
				}
			}
		}
		return s
	}
	transposes := []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans}
	for _, procs := range []int{1, 4} {
		prev := runtime.GOMAXPROCS(procs)
		for _, size := range sizes {
			m, n, k := size[0], size[1], size[2]
			for _, tA := range transposes {
				for _, tB := range transposes {
					ra, ca, rb, cb := m, k, k, n
					if tA != blas.NoTrans {
						ra, ca = k, m
					}
					if tB != blas.NoTrans {
						rb, cb = n, k
					}
					lda, ldb, ldc := ca+rnd.IntN(3), cb+rnd.IntN(3), n+rnd.IntN(3)
					a := complexInts[T](rnd, (ra-1)*lda+ca)
					b := complexInts[T](rnd, (rb-1)*ldb+cb)
					c := complexInts[T](rnd, (m-1)*ldc+n)
					alpha := []T{1, -1, 2 - 1i}[rnd.IntN(3)]
					beta := []T{0, 1, 1 + 2i}[rnd.IntN(3)]

					want := slices.Clone(c)
					ar, bc := rows(tA, m, k, a, lda), rows(tB, k, n, b, ldb)
					for i := range m {
						wi := want[i*ldc : i*ldc+n]
						for j := range wi {
							wi[j] *= beta
						}
						for l := range k {
							v := alpha * ar[i*k+l]
							for j, w := range bc[l*n : l*n+n] {
								wi[j] += v * w
							}
						}
					}
					zgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
					if !slices.Equal(c, want) {
						t.Errorf("procs=%d tA=%c tB=%c m=%d n=%d k=%d alpha=%v beta=%v: unexpected result", procs, tA, tB, m, n, k, alpha, beta)
					}
				}
			}
		}
		runtime.GOMAXPROCS(prev)
	}
}

func testPackedComplexTrsm[T packedComplex](t *testing.T, shape *gemm.Shape, tol, tiny, large float64, ztrsm func(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha T, a []T, lda int, b []T, ldb int)) {
	if shape.MR == 0 {
		t.Skip("no packed kernels")
	}
	rnd := rand.New(rand.NewPCG(1, 1))
	same := func(x, y float64) bool { return x == y || math.IsNaN(x) && math.IsNaN(y) }
	for _, k := range []int{8, 16, 17, 24, 33, 40, 70, 129} {
		for _, vecs := range []int{1, 3, 5, 6, 8, 16, 40, 100} {
			for _, side := range []blas.Side{blas.Left, blas.Right} {
				for _, ul := range []blas.Uplo{blas.Upper, blas.Lower} {
					for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
						for _, d := range []blas.Diag{blas.Unit, blas.NonUnit} {
							for _, kind := range []string{"ordinary", "growth", "large", "singular"} {
								m, n := k, vecs
								if side == blas.Right {
									m, n = vecs, k
								}
								lda, ldb := k+rnd.IntN(3), n+rnd.IntN(3)
								a := complexInts[T](rnd, k*lda)
								for i := range a {
									a[i] /= T(complex(float64(4*k), 0))
								}
								for i := range k {
									a[i*lda+i] = T(complex(1.5, float64(i%3)-1))
								}
								b := complexInts[T](rnd, (m-1)*ldb+n)
								mid := k / 2 * (lda + 1)
								switch kind {
								case "growth":
									// The solution leaves the floating-point range.
									a[mid] = T(complex(tiny, tiny))
									a[mid+lda+1] = T(complex(tiny, 0))
								case "large":
									b[len(b)/2] = T(complex(large, -large))
								case "singular":
									a[mid] = 0
								}
								alpha := []T{1, 2 - 1i}[rnd.IntN(2)]
								got, want := slices.Clone(b), slices.Clone(b)
								ztrsm(side, ul, tA, d, m, n, alpha, a, lda, got, ldb)
								saved := *shape
								*shape = gemm.Shape{}
								ztrsm(side, ul, tA, d, m, n, alpha, a, lda, want, ldb)
								*shape = saved
								var largest float64
								for _, v := range want {
									if x := cmplx.Abs(complex128(v)); x <= math.MaxFloat64 {
										largest = max(largest, x)
									}
								}
								for i := range want {
									g, w := complex128(got[i]), complex128(want[i])
									if same(real(g), real(w)) && same(imag(g), imag(w)) || cmplx.Abs(g-w) <= tol*largest {
										continue
									}
									t.Errorf("%s: element %d is %v, want %v", fmt.Sprintf("%s side=%c uplo=%c trans=%c diag=%c m=%d n=%d", kind, side, ul, tA, d, m, n), i, g, w)
									break
								}
							}
						}
					}
				}
			}
		}
	}
}
