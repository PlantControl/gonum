// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"errors"
	"math/big"
	"math/rand/v2"
	"testing"
)

func TestRayRowScale(t *testing.T) {
	t.Parallel()
	var scale rayRowScale
	check := func(row []*big.Int) {
		t.Helper()
		var gcd big.Int
		for _, v := range row {
			gcd.GCD(nil, nil, &gcd, v)
		}
		want := make([]*big.Int, len(row))
		for i, v := range row {
			want[i] = new(big.Int).Quo(v, &gcd)
		}
		scale.normalize(row)
		for i, v := range row {
			if v.Cmp(want[i]) != 0 {
				t.Fatalf("entry %d of %d: got %v, want %v", i, len(row), v, want[i])
			}
		}
	}
	rnd := rand.New(rand.NewPCG(1, 2))
	for _, coeff := range [][]int64{
		nil, {1}, {-7}, {-11, 3}, {16, -8}, {-120, 240, -90, 10, -25, -7, 19},
		{60, -120, -15, -4, 1, -6}, {18, 36, -6, -6, 12},
	} {
		for _, shift := range []uint{0, 1200} {
			common := big.NewInt(1)
			if shift > 0 {
				common.Lsh(common, shift)
				common.Add(common, big.NewInt(13))
			}
			for range len(coeff) + 1 {
				row := make([]*big.Int, len(coeff))
				for i, c := range coeff {
					row[i] = new(big.Int).Mul(big.NewInt(c), common)
				}
				check(row)
				rnd.Shuffle(len(coeff), func(i, j int) { coeff[i], coeff[j] = coeff[j], coeff[i] })
			}
		}
	}
	for range 32 {
		row := make([]*big.Int, 2+rnd.IntN(160))
		common := new(big.Int).SetUint64(rnd.Uint64() | 1)
		common.Lsh(common, uint(rnd.IntN(1024)))
		for i := range row {
			v := new(big.Int).SetUint64(rnd.Uint64() | 1)
			v.Lsh(v, uint(rnd.IntN(512)))
			if rnd.IntN(2) == 0 {
				v.Neg(v)
			}
			row[i] = v.Mul(v, common)
		}
		check(row)
	}
}

func BenchmarkBoundedSimplexRoundedRay(b *testing.B) {
	rnd := rand.New(rand.NewPCG(179, 20000+plantUnbounded))
	p := planted(rnd, 20, 60, plantUnbounded, 6, 0)
	b.ReportAllocs()
	for b.Loop() {
		_, err := BoundedSimplex(p.c, p.a, p.b, p.lower, p.upper, 0)
		if !errors.Is(err, ErrUnbounded) {
			b.Fatal(err)
		}
	}
}
