// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/lapack"
)

func TestDggesScaledRotation(t *testing.T) {
	for _, scale := range [][2]float64{
		{0x1p600, 1}, {0x1p-600, 1}, {0x1p-1030, 1},
		{0x1p600, 0x1p-600}, {0x1p-600, 0x1p600},
	} {
		for _, re := range []float64{0, -0.5, 0.5} {
			for _, ld := range []int{2, 5} {
				for _, sort := range []lapack.SchurSort{lapack.SortNone, lapack.SortSelected} {
					sa, sb := scale[0], scale[1]
					t.Run(fmt.Sprintf("a=%g/b=%g/re=%g/ld=%d/sort=%c", sa, sb, re, ld, sort), func(t *testing.T) {
						testDggesScaledRotation(t, sa, sb, re, ld, sort)
					})
				}
			}
		}
	}
}

func testDggesScaledRotation(t *testing.T, sa, sb, re float64, ld int, sort lapack.SchurSort) {
	const n = 2
	rot := [n * n]float64{re, -1, 1, re}
	id := [n * n]float64{1, 0, 0, 1}
	matrix := func(scale float64, x [n * n]float64) []float64 {
		m := make([]float64, ld+n)
		for i, v := range x {
			m[(i/n)*ld+i%n] = scale * v
		}
		return m
	}
	a, b := matrix(sa, rot), matrix(sb, id)
	q, z := make([]float64, ld+n), make([]float64, ld+n)
	ar, ai, beta := make([]float64, n), make([]float64, n), make([]float64, n)
	work := make([]float64, 6*n+16)
	positive := func(_, im, _ float64) bool { return im > 0 }
	sdim, ok := Implementation{}.Dgges(lapack.SchurHess, lapack.SchurHess, sort, positive, n,
		a, ld, b, ld, ar, ai, beta, q, ld, z, ld, work, len(work), make([]bool, n))
	want := 0
	if sort == lapack.SortSelected {
		want = n
	}
	if !ok || sdim != want {
		t.Fatalf("sdim=%d ok=%t, want %d,true", sdim, ok, want)
	}
	const tol = 128 * dlamchP
	// The ratio sa/sb may itself be outside float64.
	for j, sign := range []float64{1, -1} {
		x, y, w := ar[j]/sa, ai[j]/sa, beta[j]/sb
		if !(w > 0 && math.Abs(x/w-re) <= tol && math.Abs(y/w-sign) <= tol) || re == 0 && ar[j] != 0 {
			t.Fatalf("eigenvalue %d has alpha=(%g,%g) beta=%g", j, ar[j], ai[j], beta[j])
		}
	}
	if a[ld] == 0 || b[ld] != 0 || b[1] != 0 || !(b[0] > 0 && b[ld+1] > 0) {
		t.Fatalf("invalid Schur block A=%v B=%v", a, b)
	}
	check := func(s []float64, scale float64, want [n * n]float64) {
		for i := range n {
			for j := range n {
				var got float64
				for k := range n {
					for l := range n {
						got += q[i*ld+k] * (s[k*ld+l] / scale) * z[j*ld+l]
					}
				}
				if !(math.Abs(got-want[i*n+j]) <= tol) {
					t.Fatalf("scaled reconstruction[%d,%d]=%g, want %g", i, j, got, want[i*n+j])
				}
			}
		}
	}
	check(a, sa, rot)
	check(b, sb, id)
}

func TestDggesTinyTrace(t *testing.T) {
	const s = 0x1p-600
	for _, i := range []int{0, 3} {
		a := []float64{0, -s, s, 0}
		a[i] = 0x1p-1072
		b := []float64{1, 0, 0, 1}
		ar, ai, beta := make([]float64, 2), make([]float64, 2), make([]float64, 2)
		work := make([]float64, 28)
		_, ok := Implementation{}.Dgges(lapack.SchurNone, lapack.SchurNone, lapack.SortNone, nil, 2, a, 2, b, 2, ar, ai, beta, nil, 1, nil, 1, work, len(work), nil)
		if !ok {
			t.Fatal("Dgges failed")
		}
		// A zero diagonal need not mean zero real part. Each eigenvalue
		// has real part trace(A)/2, and imaginary part ±s to rounding.
		for j, sign := range []float64{1, -1} {
			if !(beta[j] > 0 && ar[j]/beta[j] == 0x1p-1073 && math.Abs(ai[j]/s/beta[j]-sign) <= 128*dlamchP) {
				t.Errorf("a[%d] nonzero: eigenvalue %d has alpha=(%g,%g) beta=%g", i, j, ar[j], ai[j], beta[j])
			}
		}
	}
}
