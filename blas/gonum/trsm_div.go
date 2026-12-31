// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import "math"

// trsmDiv retains Go's Smith division in the ordinary range. With each
// nonzero component in [2^-340, 2^340), neither the ratio nor its products
// can underflow. Go promotes complex64 division, but cancellation at the
// ends of its range can still leave a large spurious component.
func trsmDiv[T complex64 | complex128](x, y T) T {
	n, d := complex128(x), complex128(y)
	a, b, c, e := real(n), imag(n), real(d), imag(d)
	if c == 0 || e == 0 {
		return x / y
	}
	span := uint64(340)
	if _, single := any(x).(complex64); single {
		span = 126
	}
	if trsmInRange(a, span) && trsmInRange(b, span) && trsmInRange(c, span) && trsmInRange(e, span) {
		return x / y
	}
	if !trsmFinite(a) || !trsmFinite(b) || !trsmFinite(c) || !trsmFinite(e) {
		return x / y
	}
	den := trsmDot(c, c, e, e)
	return T(complex(trsmDot(a, c, b, e).quo(den), trsmDot(b, c, -a, e).quo(den)))
}

// trsmDivRow divides the elements of x by y, or by its conjugate.
func trsmDivRow[T complex64 | complex128](x []T, y T, conj bool) {
	if conj {
		y = T(complex(real(complex128(y)), -imag(complex128(y))))
	}
	c, e := real(complex128(y)), imag(complex128(y))
	span := uint64(340)
	if _, single := any(y).(complex64); single {
		span = 126
	}
	if y == 0 || !trsmInRange(c, span) || !trsmInRange(e, span) {
		for i, v := range x {
			x[i] = trsmDiv(v, y)
		}
		return
	}
	// Do Smith's division as Go does, with the common part done once.
	swap := math.Abs(c) < math.Abs(e)
	if swap {
		c, e = e, c
	}
	ratio := e / c
	den := c + ratio*e
	for i, v := range x {
		a, b := real(complex128(v)), imag(complex128(v))
		switch {
		case !trsmInRange(a, span) || !trsmInRange(b, span):
			x[i] = trsmDiv(v, y)
		case swap:
			x[i] = T(complex((a*ratio+b)/den, (b*ratio-a)/den))
		default:
			x[i] = T(complex((a+b*ratio)/den, (b-a*ratio)/den))
		}
	}
}

func trsmInRange(x float64, span uint64) bool {
	e := math.Float64bits(x) >> 52 & 0x7ff
	return e-(1023-span) < 2*span || x == 0
}

func trsmFinite(x float64) bool {
	return math.Abs(x) <= math.MaxFloat64
}

// trsmTerm represents (hi+lo)·2^exp. Keep exponents per product:
// scaling a complex pair together can erase its smaller component.
type trsmTerm struct {
	hi, lo float64
	exp    int
}

func trsmProduct(a, b float64) trsmTerm {
	x, i := math.Frexp(a)
	y, j := math.Frexp(b)
	hi := float64(x * y)
	return trsmTerm{hi, math.FMA(x, y, -hi), i + j}
}

// Knuth's TwoSum, The Art of Computer Programming, vol. 2, §4.2.2.
func trsmTwoSum(x, y float64) (s, e float64) {
	s = x + y
	z := s - x
	return s, (x - (s - z)) + (y - z)
}

// trsmDot forms a*b+c*d. Compensate both products so cancellation of
// the rounded leading terms still leaves the difference of the tails.
func trsmDot(a, b, c, d float64) trsmTerm {
	p, q := trsmProduct(a, b), trsmProduct(c, d)
	if p.hi == 0 {
		return q
	}
	if q.hi == 0 {
		return p
	}
	if p.exp < q.exp {
		p, q = q, p
	}
	shift := q.exp - p.exp
	if shift < -110 {
		return p
	}
	s, t := trsmTwoSum(p.hi, math.Ldexp(q.hi, shift))
	u, v := trsmTwoSum(p.lo, math.Ldexp(q.lo, shift))
	w, z := trsmTwoSum(s, u)
	hi, lo := trsmTwoSum(w, z+t+v)
	return trsmTerm{hi, lo, p.exp}
}

func (x trsmTerm) quo(y trsmTerm) float64 {
	q := x.hi / y.hi
	r := math.FMA(-q, y.hi, x.hi) + (x.lo - q*y.lo)
	return math.Ldexp(q+r/y.hi, x.exp-y.exp)
}
