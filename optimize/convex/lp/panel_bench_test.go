// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type pivotFactor struct {
	basisFactor
	row []float64
}

func (p pivotFactor) btran(v []float64) { copy(v, p.row) }

func pivotFixture(m, n int, pattern string) (*bounded, *mat.Dense, []float64) {
	rng := rand.New(rand.NewPCG(121, 972))
	a := mat.NewDense(m, n, nil)
	b := make([]float64, m)
	u := make([]float64, n)
	rho := make([]float64, m)
	for j := range n {
		u[j] = 1
		if j < n/3 && pattern != "dense" {
			if j%3 != 0 {
				a.Set(j%m, j, 1)
			}
			continue
		}
		for i := range m {
			if pattern == "sparse" && rng.IntN(10) > 0 {
				continue
			}
			if pattern == "mixed" && (i < m/2 && rng.IntN(8) == 0 || i >= m/2 && rng.IntN(7) != 0) {
				continue
			}
			a.Set(i, j, rng.Float64()-.5)
		}
	}
	for i := range m {
		b[i] = rng.Float64() - .5
		if i%7 != 0 {
			rho[i] = rng.Float64() - .5
		}
	}
	factor := func(int, int, int) basisFactor { return pivotFactor{row: rho} }
	s := newBounded(factor, make([]float64, n), a, b, make([]float64, n), u, 1e-9)
	return s, a, rho
}

func BenchmarkPivotRows(b *testing.B) {
	for _, p := range []string{"sparse", "mixed", "dense"} {
		for _, pivots := range []int{4, 160} {
			b.Run(fmt.Sprintf("%s/pivots=%d", p, pivots), func(b *testing.B) {
				original, _, _ := pivotFixture(192, 1406, p)
				for b.Loop() {
					s := *original
					for i := range pivots {
						s.pivotRow(i % s.m)
					}
				}
			})
		}
	}
}
