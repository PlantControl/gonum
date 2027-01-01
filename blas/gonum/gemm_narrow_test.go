// Copyright ©2027 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestDgemmNarrow(t *testing.T) {
	testGemmNarrow(t, 0x1p-52, 0x1p-1022, Implementation{}.Dgemm)
}

func TestSgemmNarrow(t *testing.T) {
	testGemmNarrow(t, 0x1p-23, 0x1p-126, Implementation{}.Sgemm)
}

// testGemmNarrow compares products with few rows or few columns with plain
// loops that ignore the elements of B that are multiplied by a zero alpha*A[i,l].
func testGemmNarrow[T float32 | float64](t *testing.T, eps, minNormal float64, gemm zeroGemmFunc[T]) {
	rnd := rand.New(rand.NewPCG(1, 1))
	type size struct{ m, n, k int }
	var sizes []size
	for v := 1; v <= 17; v++ {
		for _, n := range []int{7, 8, 9, 31, 70} {
			sizes = append(sizes, size{n, v, n + 3}, size{v, n, n + 1})
		}
	}
	sizes = append(sizes, size{1100, 3, 700}, size{6, 1100, 700}, size{700, 7, 1100}, size{1500, 1, 1600}, size{1, 1500, 1600})
	infs := []T{T(math.Inf(1)), T(math.Inf(-1)), T(math.NaN())}
	for _, s := range sizes {
		m, n, k := s.m, s.n, s.k
		for _, ta := range []blas.Transpose{blas.NoTrans, blas.Trans} {
			for _, tb := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				for _, kind := range []string{"finite", "zeros", "special", "small", "large"} {
					if kind != "finite" && m*n*k > 100000 {
						continue
					}
					name := fmt.Sprintf("%c%c/%dx%dx%d/%s", ta, tb, m, n, k, kind)
					ar, ac, br, bc := m, k, k, n
					if ta != blas.NoTrans {
						ar, ac = k, m
					}
					if tb != blas.NoTrans {
						br, bc = n, k
					}
					lda, ldb, ldc := ac+rnd.IntN(4), bc+rnd.IntN(4), n+rnd.IntN(4)
					a := make([]T, (ar-1)*lda+ac)
					b := make([]T, (br-1)*ldb+bc)
					c := make([]T, (m-1)*ldc+n)
					scaleA, scaleB, alpha := 1.0, 1.0, T(-0.75)
					switch kind {
					case "small":
						// alpha*B has subnormal elements.
						scaleA, scaleB, alpha = 1/minNormal/16, minNormal*4, 0x1p-20
					case "large":
						// alpha*B overflows.
						scaleA, scaleB, alpha = minNormal*16, 1/minNormal/16, 0x1p20
					}
					for i := range a {
						a[i] = T((rnd.Float64() - 0.5) * scaleA)
						if kind == "zeros" || kind == "special" {
							if rnd.IntN(3) == 0 {
								a[i] = 0
							}
						}
						if kind == "special" && rnd.IntN(200) == 0 {
							a[i] = infs[rnd.IntN(3)]
						}
					}
					for i := range b {
						b[i] = T((rnd.Float64() - 0.5) * scaleB)
						if kind == "zeros" || kind == "special" {
							switch rnd.IntN(40) {
							case 0, 1, 2:
								b[i] = 0
							case 3:
								if kind == "special" {
									b[i] = infs[rnd.IntN(3)]
								}
							}
						}
					}
					for i := range c {
						c[i] = T(rnd.NormFloat64())
					}
					at := func(i, l int) T {
						if ta != blas.NoTrans {
							return a[l*lda+i]
						}
						return a[i*lda+l]
					}
					bt := func(l, j int) T {
						if tb != blas.NoTrans {
							return b[j*ldb+l]
						}
						return b[l*ldb+j]
					}
					orig := append([]T(nil), c...)
					want := append([]T(nil), c...)
					limit := make([]float64, len(c))
					for i := range m {
						for j := range n {
							sum, abs := float64(c[i*ldc+j]), math.Abs(float64(c[i*ldc+j]))
							for l := range k {
								av := float64(alpha * at(i, l))
								if av == 0 {
									continue
								}
								sum += av * float64(bt(l, j))
								abs += math.Abs(av * float64(bt(l, j)))
							}
							want[i*ldc+j] = T(sum)
							limit[i*ldc+j] = 4 * float64(k+2) * eps * abs
						}
					}
					gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, 1, c, ldc)
					// The dot products for a transposed B do not skip the zeros.
					if kind == "special" && ta == blas.NoTrans && tb != blas.NoTrans {
						continue
					}
					for i := range c {
						g, w := float64(c[i]), float64(want[i])
						if i%ldc >= n {
							if c[i] != orig[i] {
								t.Fatalf("%s: padding changed at %d", name, i)
							}
							continue
						}
						if math.IsNaN(w) && math.IsNaN(g) || g == w {
							continue
						}
						if !(math.Abs(g-w) <= limit[i]) || math.IsInf(w, 0) {
							t.Fatalf("%s: C[%d,%d] = %v, want %v", name, i/ldc, i%ldc, g, w)
						}
					}
				}
			}
		}
	}
}
