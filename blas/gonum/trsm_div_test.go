// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestZtrsmDivisionRange(t *testing.T) {
	const (
		h    = 0x1p1023
		tiny = math.SmallestNonzeroFloat64
		eps  = 0x1p-52
	)
	for _, tc := range []struct{ b, d complex128 }{
		{complex(h, h), 1 + 1i},
		{complex(h, h), complex(h, h)},
		{1 + 1i, complex(h, h)},
		{complex(math.MaxFloat64, math.MaxFloat64), 1 + 1i},
		{complex(tiny, tiny), complex(tiny, 2*tiny)},
		{complex(tiny, tiny), complex(2*tiny, -tiny)},
		{complex(0, h), complex(tiny, 0x1p20)},
		{complex(h, 0), complex(0x1p20, -tiny)},
		{complex(h*(1+eps), h), complex(1, 1-eps)},
		{complex(h, h*(1+eps)), complex(1-eps, 1)},
		{complex(49*0x1p1018, 0x1p1018), 49 + 1i},
	} {
		checkTrsmDivision(t, impl.Ztrsm, tc.b, tc.d, exactTrsmDivision(tc.b, tc.d))
	}
	x, y := complex(6.7, -3.1), complex(2.3, 7.3)
	checkTrsmDivision(t, impl.Ztrsm, x, y, x/y)
}

func TestCtrsmDivisionRange(t *testing.T) {
	const (
		h    = 0x1p127
		tiny = math.SmallestNonzeroFloat32
		eps  = 0x1p-23
	)
	for _, tc := range []struct{ b, d complex64 }{
		{complex(h, h), 1 + 1i},
		{complex(h, h), complex(h, h)},
		{1 + 1i, complex(h, h)},
		{complex(math.MaxFloat32, math.MaxFloat32), 1 + 1i},
		{complex(tiny, tiny), complex(tiny, 2*tiny)},
		{complex(0, h), complex(tiny, 0x1p20)},
		{complex(h*(1+eps), h), complex(1, 1-eps)},
		{complex(49*0x1p122, 0x1p122), 49 + 1i},
	} {
		want := exactTrsmDivision(complex128(tc.b), complex128(tc.d))
		checkTrsmDivision(t, impl.Ctrsm, tc.b, tc.d, complex64(want))
	}
	x, y := complex64(6.7-3.1i), complex64(2.3+7.3i)
	checkTrsmDivision(t, impl.Ctrsm, x, y, x/y)
}

func exactTrsmDivision(x, y complex128) complex128 {
	mul := func(a, b float64) *big.Rat {
		return new(big.Rat).Mul(new(big.Rat).SetFloat64(a), new(big.Rat).SetFloat64(b))
	}
	a, b, c, d := real(x), imag(x), real(y), imag(y)
	den := new(big.Rat).Add(mul(c, c), mul(d, d))
	r := new(big.Rat).Add(mul(a, c), mul(b, d))
	i := new(big.Rat).Sub(mul(b, c), mul(a, d))
	re, _ := r.Quo(r, den).Float64()
	im, _ := i.Quo(i, den).Float64()
	return complex(re, im)
}

func checkTrsmDivision[T complex64 | complex128](t *testing.T, solve func(blas.Side, blas.Uplo, blas.Transpose, blas.Diag, int, int, T, []T, int, []T, int), x, d, want T) {
	t.Helper()
	const pad = 3 - 5i
	for _, side := range []blas.Side{blas.Left, blas.Right} {
		for _, uplo := range []blas.Uplo{blas.Upper, blas.Lower} {
			for _, trans := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
				v := d
				if trans == blas.ConjTrans {
					v = T(cmplx.Conj(complex128(d)))
				}
				a := []T{v, 0, pad, 0, v, pad}
				b := []T{x, x, pad, x, x, pad}
				solve(side, uplo, trans, blas.NonUnit, 2, 2, 1, a, 3, b, 3)
				if b[0] != want || b[1] != want || b[3] != want || b[4] != want || b[2] != pad || b[5] != pad {
					t.Errorf("%c%c%c %g/%g: got %g want %g", side, uplo, trans, x, d, b, want)
				}
			}
		}
	}
}
