// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestTrsvUpdateOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 163))
	for _, n := range []int{1, 2, 3, 7, 8, 9, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 192, 257} {
		for _, ul := range []blas.Uplo{blas.Lower, blas.Upper} {
			for _, diag := range []blas.Diag{blas.Unit, blas.NonUnit} {
				lda := n + 5
				a := make([]float64, (n-1)*lda+n)
				single := make([]float32, len(a))
				for i := range a {
					r, c := i/lda, i%lda
					switch {
					case r == c && diag == blas.NonUnit:
						a[i] = 1 + rng.Float64()
					case c < n && (ul == blas.Upper && c > r || ul == blas.Lower && c < r):
						a[i] = (rng.Float64() - .5) / 8
					default:
						a[i] = math.NaN()
					}
					single[i] = float32(a[i])
				}
				for _, tr := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
					x := make([]float64, n)
					y := make([]float32, n)
					for i := range x {
						x[i] = rng.Float64() - .5
						y[i] = float32(x[i])
					}
					want := triangularReference(ul, tr, diag, n, a, lda, x)
					want32 := triangularReference(ul, tr, diag, n, single, lda, y)
					impl.Dtrsv(ul, tr, diag, n, a, lda, x, 1)
					impl.Strsv(ul, tr, diag, n, single, lda, y, 1)
					if !slices.Equal(x, want) || !slices.Equal(y, want32) {
						t.Fatalf("unexpected rounding or read from unused triangle at n=%d uplo=%c trans=%c diag=%c", n, ul, tr, diag)
					}
				}
			}
		}
	}
}

func triangularReference[T float32 | float64](ul blas.Uplo, tr blas.Transpose, diag blas.Diag, n int, a []T, lda int, x []T) []T {
	v := slices.Clone(x)
	lower := (ul == blas.Lower) == (tr == blas.NoTrans)
	for k := range n {
		i, lo, hi := k, 0, k
		if !lower {
			i = n - 1 - k
			lo, hi = i+1, n
		}
		if tr == blas.NoTrans {
			var sum T
			for j := lo; j < hi; j++ {
				sum += v[j] * a[i*lda+j]
			}
			v[i] -= sum
		} else {
			for r := range k {
				j := r
				if !lower {
					j = n - 1 - r
				}
				v[i] -= v[j] * a[j*lda+i]
			}
		}
		if diag == blas.NonUnit {
			v[i] /= a[i*lda+i]
		}
	}
	return v
}

func BenchmarkDtrsvBasis(b *testing.B) {
	for _, n := range []int{8, 16, 24, 32, 192, 512} {
		rng := rand.New(rand.NewPCG(3, 41))
		a := make([]float64, n*n)
		input := make([]float64, n)
		x := make([]float64, n)
		for i := range a {
			a[i] = (rng.Float64() - .5) / 16
		}
		for i := range n {
			a[i*n+i] = 1 + rng.Float64()
			input[i] = rng.Float64() - .5
		}
		for _, ul := range []blas.Uplo{blas.Lower, blas.Upper} {
			for _, tr := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				diag := blas.Unit
				if ul == blas.Upper {
					diag = blas.NonUnit
				}
				b.Run(fmt.Sprintf("n=%d/uplo=%c/trans=%c", n, ul, tr), func(b *testing.B) {
					for b.Loop() {
						copy(x, input)
						impl.Dtrsv(ul, tr, diag, n, a, n, x, 1)
					}
				})
			}
		}
	}
}
