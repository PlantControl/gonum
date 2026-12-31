// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && amd64 && !noasm && !gccgo && !safe

package c128

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// TestGenericFallback checks that the kernels take the fallback when the CPU lacks
// AVX2, and that it agrees with the vector kernels.
func TestGenericFallback(t *testing.T) {
	if !useAVX {
		t.Skip("no AVX2 to compare with")
	}
	defer func() { useAVX = true }()

	const alpha = 2 - 3i
	rnd := rand.New(rand.NewPCG(1, 1))
	// Small integers make every operation exact, whatever the order.
	random := func(n int) []complex128 {
		s := make([]complex128, n)
		for i := range s {
			s[i] = complex(float64(rnd.IntN(17)-8), float64(rnd.IntN(17)-8))
		}
		return s
	}
	for n := range 20 {
		x, y := random(3*n+1), random(3*n+1)
		un := uintptr(n)
		run := func(avx bool) map[string][]complex128 {
			useAVX = avx
			got := make(map[string][]complex128)
			// Unequal lengths check that the shortest slice bounds the work.
			for _, extra := range [][3]int{{}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}} {
				x, y := x[:n+min(extra[0], 2*n)], y[:n+min(extra[1], 2*n)]
				name := fmt.Sprint(extra)
				got["DotcUnitary"+name] = []complex128{DotcUnitary(x, y)}
				got["DotuUnitary"+name] = []complex128{DotuUnitary(x, y)}
				dst := append([]complex128(nil), y...)
				AxpyUnitary(alpha, x, dst)
				got["AxpyUnitary"+name] = dst
				dst = make([]complex128, n+extra[2])
				AxpyUnitaryTo(dst, alpha, x, y)
				got["AxpyUnitaryTo"+name] = dst
			}
			got["DotcInc"] = []complex128{DotcInc(x, y, un, 2, 3, 1, 0)}
			got["DotuInc"] = []complex128{DotuInc(x, y, un, 2, 3, 1, 0)}
			dst := append([]complex128(nil), y...)
			AxpyInc(alpha, x, dst, un, 2, 3, 1, 0)
			got["AxpyInc"] = dst
			dst = make([]complex128, 2*n+1)
			AxpyIncTo(dst, 2, 1, alpha, x, y, un, 2, 3, 1, 0)
			got["AxpyIncTo"] = dst
			dst = append([]complex128(nil), x...)
			ScalUnitary(alpha, dst)
			got["ScalUnitary"] = dst
			dst = append([]complex128(nil), x...)
			ScalInc(alpha, dst, un, 3)
			got["ScalInc"] = dst
			return got
		}
		want, got := run(true), run(false)
		for name, w := range want {
			for i, v := range w {
				if got[name][i] != v {
					t.Errorf("n=%d %s: unexpected element %d without AVX2: got:%v want:%v", n, name, i, got[name][i], v)
				}
			}
		}
	}
	useAVX = false
	x := random(9)
	allocs := testing.AllocsPerRun(10, func() { DotcUnitary(x, x) })
	if allocs != 0 {
		t.Errorf("unexpected allocations without AVX2: got:%v want:0", allocs)
	}
}
