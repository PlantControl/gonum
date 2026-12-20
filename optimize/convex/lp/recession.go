// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// recedes reports whether the objective falls without limit along d from
// the current point, which must be feasible: d keeps every finite bound
// over a step that moves its largest entry by 1/pivotTol, leaves A x
// unchanged to the accuracy asked of a solution, and lowers the cost. The
// bound test is more than a sign test: a small entry towards a bound with
// little room left stops the step early.
func (s *bounded) recedes(d []float64) bool {
	strict, _ := s.rayProof(d)
	return strict
}

// rayProof checks the proposed move against finite bounds. Removing
// the bounded entries leaves a candidate for the recession cone.
func (s *bounded) rayProof(d []float64) (strict, weak bool) {
	peak := 0.
	for _, v := range d {
		peak = math.Max(peak, math.Abs(v))
	}
	if !(peak > 0 && peak <= math.MaxFloat64) {
		return false, false
	}
	strict = true
	var fall, lo, size float64
	clear(s.work)
	exact := true
	for j, v := range d {
		if v == 0 {
			continue
		}
		if j >= s.n || s.rayEntry(j, v, 0) == 0 {
			room := s.upper[j] - s.x[j]
			if v < 0 {
				room = s.x[j] - s.lower[j]
			}
			if math.Abs(v) > peak*roundTol && s.blocksRay(v, room, peak) {
				strict = false
			}
			continue
		}
		cost := float64(s.c[j] * v)
		if lostProduct(s.c[j], v, cost) {
			return false, false
		}
		fall, lo = sumProduct(fall, lo, s.c[j], v, cost)
		size += math.Abs(cost)
		if !exact {
			continue
		}
		for k := s.start[j]; k < s.start[j+1]; k++ {
			i, a := s.index[k], s.value[k]
			t := float64(a * v)
			z := s.work[i] + t
			if lostProduct(a, v, t) || math.FMA(a, v, -t) != 0 || z-s.work[i] != t || z-t != s.work[i] {
				exact = false
				break
			}
			s.work[i] = z
		}
	}
	fall += lo
	if !(fall < -s.tol*math.Max(peak, size)) {
		return false, false
	}
	if exact {
		for _, v := range s.work {
			if v != 0 {
				exact = false
				break
			}
		}
	}
	if (!exact || !(fall < -0x1p-49*float64(len(d))*size)) && !s.proveRay(d, peak) {
		return false, false
	}
	return strict, true
}

func (s *bounded) rayEntry(j int, v, cut float64) float64 {
	if math.Abs(v) <= cut || v < 0 && !math.IsInf(s.lower[j], -1) || v > 0 && !math.IsInf(s.upper[j], 1) {
		return 0
	}
	return v
}

// Rounding can hide an inconsistency between several rows. Look for
// an exact decreasing direction on the moving columns and the slacks
// first, then allow a correction in other open columns.
func (s *bounded) proveRay(d []float64, peak float64) bool {
	if s.nearbyRay(d, 0) || s.nearbyRay(d, peak*roundTol) || s.nearbyRay(d, peak*pivotTol) {
		return true
	}
	// A direction can contain spurious entries on almost degenerate
	// columns. Solve on the largest entries before adding those columns.
	trim := 0x1p-26 * peak
	return s.exactRay(d, trim, false) || s.exactRay(d, 0, false) || s.exactRay(d, 0, true)
}

func (s *bounded) exactRay(d []float64, cut float64, all bool) bool {
	if s.stopped {
		return false
	}
	// Limit the cost of exact arithmetic by the size of the support.
	const maxRows, maxCols = 48, 160
	if all && s.m > maxRows {
		return false
	}
	// Scale the objective to -1. Orient one-sided columns so all
	// their new coordinates must be nonnegative.
	type row map[int]*big.Int
	rows := make([]row, s.m+1)
	var scale big.Rat
	add := func(i, j int, a float64) {
		if a == 0 {
			return
		}
		if rows[i] == nil {
			rows[i] = make(row)
		}
		scale.SetFloat64(a)
		z := new(big.Int).Set(scale.Num())
		rows[i][j] = z.Lsh(z, uint(1075-scale.Denom().BitLen()))
	}
	if math.IsNaN(s.tol) || math.IsInf(s.tol, 0) {
		return false
	}
	count, activeRows := 0, 0
	add(s.m, s.n, -1)
	free := make([]bool, s.n)
	priority := make([]int, s.n)
	for j := range s.n {
		up, down := math.IsInf(s.upper[j], 1), math.IsInf(s.lower[j], -1)
		if !up && !down {
			continue
		}
		free[j] = up && down
		switch {
		case s.rayEntry(j, d[j], cut) != 0:
			if s.start[j+1] > s.start[j]+1 {
				priority[j] = 1
			}
		case !all:
			continue
		case free[j]:
			priority[j] = 2
		case s.start[j+1] == s.start[j]+1:
			priority[j] = 3
		default:
			priority[j] = 4
		}
		count++
		if count > maxCols || math.IsNaN(s.c[j]) || math.IsInf(s.c[j], 0) {
			return false
		}
		sign := 1.
		if !up {
			sign = -1
		}
		for k := s.start[j]; k < s.start[j+1]; k++ {
			if math.IsNaN(s.value[k]) || math.IsInf(s.value[k], 0) {
				return false
			}
			if rows[s.index[k]] == nil {
				activeRows++
				if activeRows > maxRows {
					return false
				}
			}
			add(s.index[k], j, sign*s.value[k])
		}
		add(s.m, j, sign*s.c[j])
	}
	h := 0
	for _, r := range rows {
		if len(r) != 0 {
			rows[h] = r
			h++
		}
	}
	rows = rows[:h]
	head := make([]int, len(rows))
	var mul, alpha, beta, gcd big.Int
	var reduce rayRowScale
	var terms []*big.Int
	one := big.NewInt(1)
	for _, r := range rows {
		var shift uint = 1074
		for _, v := range r {
			shift = min(shift, v.TrailingZeroBits())
		}
		for _, v := range r {
			v.Rsh(v, shift)
		}
	}
	pivot := func(i, j int) {
		head[i] = j
		p := rows[i]
		if p[j].Sign() < 0 {
			for _, v := range p {
				v.Neg(v)
			}
		}
		for l, r := range rows {
			if l == i || r[j] == nil {
				continue
			}
			gcd.GCD(nil, nil, p[j], r[j])
			beta.Quo(r[j], &gcd)
			alpha.Quo(p[j], &gcd)
			delete(r, j)
			if alpha.Cmp(one) != 0 {
				// A separate receiver lets Mul reuse its storage.
				for _, a := range r {
					a.Set(mul.Mul(a, &alpha))
				}
			}
			for k, a := range p {
				if k == j {
					continue
				}
				mul.Mul(a, &beta)
				if v := r[k]; v == nil {
					r[k] = new(big.Int).Neg(&mul)
				} else if v.Sub(v, &mul).Sign() == 0 {
					delete(r, k)
				}
			}
			terms = terms[:0]
			for _, v := range r {
				terms = append(terms, v)
			}
			reduce.normalize(terms)
		}
	}
	for i, r := range rows {
		j := -1
		for k := range r {
			if k == s.n {
				continue
			}
			if j < 0 || priority[k] < priority[j] || priority[k] == priority[j] && k < j {
				j = k
			}
		}
		if j < 0 {
			if r[s.n] != nil {
				return false
			}
			head[i] = -1
			continue
		}
		pivot(i, j)
	}
	// Zero-cost dual simplex, Bland's least-index rule ("New finite
	// pivoting rules for the simplex method", 1977).
	for range 2*len(rows) + s.n {
		leave := -1
		for i, r := range rows {
			if h := head[i]; h >= 0 && !free[h] && r[s.n] != nil && r[s.n].Sign() < 0 && (leave < 0 || h < head[leave]) {
				leave = i
			}
		}
		if leave < 0 {
			var norm, sum, x big.Rat
			for i, r := range rows {
				h := head[i]
				if h < 0 || r[s.n] == nil {
					continue
				}
				x.SetFrac(r[s.n], r[h])
				x.Abs(&x)
				if norm.Cmp(&x) < 0 {
					norm.Set(&x)
				}
				x.Mul(&x, scale.SetFloat64(math.Abs(s.c[h])))
				sum.Add(&sum, &x)
			}
			if norm.Cmp(&sum) < 0 {
				norm.Set(&sum)
			}
			norm.Mul(&norm, scale.SetFloat64(s.tol))
			return norm.Cmp(scale.SetInt64(1)) < 0
		}
		enter := -1
		for j, v := range rows[leave] {
			if j != s.n && (free[j] || v.Sign() < 0) && (enter < 0 || j < enter) {
				enter = j
			}
		}
		if enter < 0 {
			return false
		}
		if s.halt() {
			return false
		}
		s.iterations++
		pivot(leave, enter)
	}
	return false
}

type rayRowScale struct{ factor, rem, gcd, tmp big.Int }

// normalize divides the nonzero entries of a row by their GCD. Start
// with the GCD of the first pair and use the remainder of each division
// to check whether the common factor needs to shrink.
func (s *rayRowScale) normalize(terms []*big.Int) {
	if len(terms) == 0 {
		return
	}
	if len(terms) == 1 {
		terms[0].SetInt64(int64(terms[0].Sign()))
		return
	}
	s.factor.GCD(nil, nil, terms[0], terms[1])
	for i, v := range terms {
		if s.factor.BitLen() == 1 {
			return
		}
		s.tmp.QuoRem(v, &s.factor, &s.rem)
		v.Set(&s.tmp)
		if s.rem.Sign() == 0 {
			continue
		}
		// If v = q f + r, divide by g = gcd(f,r) instead. Every
		// quotient so far must grow by f/g, including the current q.
		s.gcd.GCD(nil, nil, &s.factor, &s.rem)
		s.factor.Quo(&s.factor, &s.gcd)
		for _, u := range terms[:i+1] {
			u.Set(s.tmp.Mul(u, &s.factor))
		}
		v.Add(v, s.rem.Quo(&s.rem, &s.gcd))
		s.factor.Set(&s.gcd)
	}
}

// If W=A diag(d) has a right inverse, correct the residual in all
// rows together. With ||I-WR||<1, some correction to 1 has norm at most
// ||R|| ||W 1|| / (1-||I-WR||). Row scaling preserves the null space.
func (s *bounded) nearbyRay(d []float64, cut float64) bool {
	idx := make([]int, s.m)
	scales := make([]float64, s.m)
	var cols []int
	var cost, size, peak float64
	for j := range s.n {
		v := s.rayEntry(j, d[j], cut)
		if v == 0 {
			continue
		}
		cols = append(cols, j)
		peak = math.Max(peak, math.Abs(v))
		t := float64(s.c[j] * v)
		if s.c[j] != 0 && math.Abs(t) < 0x1p-1022 {
			return false
		}
		cost += t
		size += math.Abs(t)
		for k := s.start[j]; k < s.start[j+1]; k++ {
			i := s.index[k]
			z := math.Abs(v * s.value[k])
			if z < 0x1p-1022 || math.IsInf(z, 0) {
				return false
			}
			scales[i] = math.Max(scales[i], z)
		}
	}
	m, n := 0, len(cols)
	for i, v := range scales {
		if v != 0 {
			idx[i] = m
			m++
		}
	}
	if m == 0 || n <= m || n > 512 {
		return false
	}
	data := make([]float64, m*n)
	for l, j := range cols {
		for k := s.start[j]; k < s.start[j+1]; k++ {
			i := s.index[k]
			data[idx[i]*n+l] = d[j] * s.value[k] / scales[i]
		}
	}
	w := mat.NewDense(m, n, data)
	id := mat.NewDense(m, m, nil)
	var residual float64
	for i := range m {
		id.Set(i, i, 1)
		var v float64
		for _, z := range data[i*n:][:n] {
			v += z
		}
		residual = math.Max(residual, math.Abs(v))
	}
	var r, e mat.Dense
	if r.Solve(w, id) != nil {
		return false
	}
	e.Mul(w, &r)
	e.Sub(id, &e)
	// Allow roundoff in each scaled coefficient, the dot products and
	// norms (Higham, Accuracy and Stability of Numerical Algorithms, Ch. 3).
	gamma := 0x1p-49 * float64(n+1)
	a, b := w.Norm(math.Inf(1)), r.Norm(math.Inf(1))
	eta := e.Norm(math.Inf(1)) + gamma*(1+a*b)
	if !(eta < .5) {
		return false
	}
	change := 2*b*(residual+gamma*a)/(1-eta) + gamma
	return change < .5 && cost < -change*size-2*s.tol*math.Max(peak, size)
}
