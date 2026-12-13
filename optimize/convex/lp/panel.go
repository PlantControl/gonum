// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"math"

	"plantcontrol.org/v1/gonum/internal/asm/f64"
)

// A pivotPanel splits B⁻¹[r,:] A into independent column products.
// Keeping the short columns out of the panel avoids streaming zeros
// for slack columns and inactive plans.
type pivotPanel struct {
	long, short []int
	work        []float64
	rows        []packedRow
}

type packedRow struct {
	values []float64
	at     []int // nil for a row stored densely
}

// packRows gathers long columns, using contiguous storage only for their
// dense rows. Leave unsorted columns alone to preserve summation order.
func (s *bounded) packRows() *pivotPanel {
	p := &pivotPanel{}
	counts := make([]int, s.m)
	live := 0
	for j := range s.n {
		rows := s.index[s.start[j]:s.start[j+1]]
		if len(rows) < s.m/8 {
			p.short = append(p.short, j)
			continue
		}
		if s.status[j] != basic && s.lower[j] != s.upper[j] {
			live += len(rows)
		}
		prev := -1
		for k, i := range rows {
			// The panel skips zero multipliers, unlike a column dot.
			v := s.value[s.start[j]+k]
			if i <= prev || math.IsInf(v, 0) || math.IsNaN(v) {
				return nil
			}
			counts[i]++
			prev = i
		}
		p.long = append(p.long, j)
	}
	n := len(p.long)
	if n < 64 || live < s.start[s.n]/2 {
		return nil
	}
	// At most three values per nonzero, even for the dense rows.
	size, idx := 0, 0
	for _, count := range counts {
		if count > n/3 {
			size += n
		} else {
			size += count
			idx += count
		}
	}
	p.work = make([]float64, n)
	p.rows = make([]packedRow, s.m)
	values := make([]float64, size)
	index := make([]int, idx)
	for i, count := range counts {
		if count > n/3 {
			p.rows[i].values, values = values[:n], values[n:]
		} else {
			p.rows[i].values, values = values[:count], values[count:]
			p.rows[i].at, index = index[:count], index[count:]
		}
	}
	clear(counts)
	for a, j := range p.long {
		for k := s.start[j]; k < s.start[j+1]; k++ {
			i := s.index[k]
			r := p.rows[i]
			if r.at == nil {
				r.values[a] = s.value[k]
			} else {
				t := counts[i]
				r.at[t], r.values[t] = a, s.value[k]
				counts[i]++
			}
		}
	}
	return p
}

func (p *pivotPanel) product(s *bounded) bool {
	dst := p.work
	clear(dst)
	for i, v := range s.rho {
		if v != 0 {
			// The padded zeros must not turn an infinite multiplier into NaN.
			if math.IsInf(v, 0) || math.IsNaN(v) {
				return false
			}
			r := p.rows[i]
			if r.at == nil {
				f64.AxpyUnitary(v, r.values, dst)
			} else {
				for k, x := range r.values {
					dst[r.at[k]] += v * x
				}
			}
		}
		s.arow[s.n+i] = v * s.value[s.start[s.n+i]]
	}
	for i, j := range p.long {
		s.arow[j] = dst[i]
	}
	for _, j := range p.short {
		if s.status[j] == basic || s.lower[j] == s.upper[j] {
			continue
		}
		s.arow[j] = s.columnDot(j)
	}
	return true
}
