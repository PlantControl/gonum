// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/lapack"
)

func TestDggbalDecimalTie(t *testing.T) {
	a := []float64{0, 0, -1, 0}
	b := []float64{10, 0, 0.1, 1}
	var l, r [2]float64
	ilo, ihi := Implementation{}.Dggbal(lapack.Scale, 2, a, 2, b, 2, l[:], r[:], make([]float64, 12))
	if ilo != 0 || ihi != 1 || l != [2]float64{0.1, 10} || r != [2]float64{1, 1} {
		t.Fatalf("range [%d,%d], lscale %v, rscale %v", ilo, ihi, l, r)
	}
	if !slices.Equal(a, []float64{0, 0, -10, 0}) || !slices.Equal(b, []float64{1, 0, 1, 10}) {
		t.Fatalf("balanced A=%v, B=%v", a, b)
	}
}

func TestDggbalLog10(t *testing.T) {
	for k := -307; k <= 308; k++ {
		x, err := strconv.ParseFloat("1e"+strconv.Itoa(k), 64)
		if err != nil {
			t.Fatal(err)
		}
		if got := dggbalLog10(x); got != float64(k) {
			t.Errorf("log10(%g)=%g, want %d", x, got, k)
		}
	}
	for _, x := range []float64{math.Nextafter(0.1, 1), math.Nextafter(1, 0), math.Nextafter(1, 2), 7.5, math.SmallestNonzeroFloat64, math.MaxFloat64} {
		if got, want := dggbalLog10(x), math.Log10(x); got != want {
			t.Errorf("log10(%g)=%g, want %g", x, got, want)
		}
	}
}
