// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"slices"
)

// The same scalar diagonal may act on one row or one column of B.
// Preserve the original rounding order unless an intermediate runs out
// of range. A right-side non-transposed solve skips scaled zeros.
func trsmRealScalar[T float32 | float64](alpha, x, d T, divideFirst, skipZero bool) T {
	var tmp, z T
	if divideFirst {
		tmp = x / d
		z = tmp * alpha
	} else {
		tmp = alpha * x
		if skipZero && x == 0 {
			return tmp
		}
		z = tmp / d
	}
	tiny := 0x1p-1022
	if _, single := any(x).(float32); single {
		tiny = 0x1p-126
	}
	if x == 0 || math.Abs(float64(tmp)) >= tiny && trsmFinite(float64(tmp)) && trsmFinite(float64(z)) {
		return z
	}
	if !trsmFinite(float64(alpha)) || !trsmFinite(float64(x)) || !trsmFinite(float64(d)) {
		return z
	}
	return T(trsmProduct(float64(alpha), float64(x)).quo(trsmProduct(float64(d), 1)))
}

func trsmNeedsScale[T complex64 | complex128](alpha, d T, b []T, m, n, ldb int) bool {
	if !trsmOrdinary(alpha) || !trsmOrdinary(d) {
		return true
	}
	for i := range m {
		for _, x := range b[i*ldb : i*ldb+n] {
			if !trsmOrdinary(x) {
				return true
			}
		}
	}
	return false
}

func trsmOrdinary[T complex64 | complex128](x T) bool {
	// Four factors in the smallest intermediate component of x/d:
	// e.g. imag(x)*imag(d)/real(d)². Include room for cancellation.
	span := uint64(220)
	if _, single := any(x).(complex64); single {
		span = 24
	}
	z := complex128(x)
	return trsmInRange(real(z), span) && trsmInRange(imag(z), span)
}

func trsmComplexScalar[T complex64 | complex128](x, alpha, d T, divideFirst, skipZero bool) T {
	if !trsmOrdinary(alpha) || !trsmOrdinary(x) || !trsmOrdinary(d) {
		a, b, c := complex128(alpha), complex128(x), complex128(d)
		if trsmFiniteComplex(a) && trsmFiniteComplex(b) && trsmFiniteComplex(c) {
			den := trsmDot(real(c), real(c), imag(c), imag(c))
			re := trsmNumerator(a, b, c)
			im := trsmNumerator(complex(imag(a), -real(a)), b, c)
			return T(complex(re.quo(den), im.quo(den)))
		}
	}
	if divideFirst {
		return trsmDiv(x, d) * alpha
	}
	tmp := x * alpha
	if skipZero && tmp == 0 {
		return tmp
	}
	return trsmDiv(tmp, d)
}

func trsmFiniteComplex(x complex128) bool {
	return trsmFinite(real(x)) && trsmFinite(imag(x))
}

// trsmNumerator computes real(a*b*conj(d)). Each triple product has
// up to 159 significant bits. Keep the four products in a short exact
// expansion until cancellations have exposed the leading component.
func trsmNumerator(a, b, d complex128) trsmTerm {
	type product struct {
		words [4]float64
		exp   int
	}
	mul := func(x, y, z float64) product {
		p := trsmProduct(x, y)
		m, e := math.Frexp(z)
		h, l := float64(p.hi*m), float64(p.lo*m)
		return product{[4]float64{h, math.FMA(p.hi, m, -h), l, math.FMA(p.lo, m, -l)}, p.exp + e}
	}
	terms := [...]product{
		mul(real(a), real(b), real(d)),
		mul(-imag(a), imag(b), real(d)),
		mul(real(a), imag(b), imag(d)),
		mul(imag(a), real(b), imag(d)),
	}
	slices.SortFunc(terms[:], func(x, y product) int { return y.exp - x.exp })
	var sum [16]float64
	var n, e int
	for i, p := range terms {
		// A gap of 230 bits makes the remaining terms negligible unless
		// the group cancels. Even three such shifts leave the tails normal.
		if n == 0 {
			e = p.exp
		} else if terms[i-1].exp-p.exp > 230 {
			break
		}
		// Shewchuk, Adaptive Precision Floating-Point Arithmetic
		// and Fast Robust Geometric Predicates, Grow-Expansion.
		for _, x := range p.words {
			x = math.Ldexp(x, p.exp-e)
			k := 0
			for _, y := range sum[:n] {
				var r float64
				x, r = trsmTwoSum(x, y)
				if r != 0 {
					sum[k] = r
					k++
				}
			}
			if x != 0 {
				sum[k] = x
				k++
			}
			n = k
		}
	}
	if n == 0 {
		return trsmTerm{}
	}
	var tail float64
	for _, x := range sum[:n-1] {
		tail += x
	}
	return trsmTerm{sum[n-1], tail, e}
}
