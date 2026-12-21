// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mat

import (
	"math"
	"testing"
)

func TestDenseExpLargeInput(t *testing.T) {
	for _, h := range []float64{0x1p32, -0x1p80, 0x1p512, 0x1p1023} {
		a := NewDense(2, 2, []float64{-1, h, 0, 0})
		original := DenseCopyOf(a)
		var dst Dense
		dst.Exp(a)
		if !Equal(a, original) {
			t.Fatalf("input changed for h=%g", h)
		}
		checkExpInput(t, &dst, []float64{math.Exp(-1), -h * math.Expm1(-1), 0, 1})
	}
}

func TestDenseExpPermutedInputs(t *testing.T) {
	const h, k = 0x1p900, -0x1p88
	a, b := math.Exp(-2), math.Exp(-1)
	u, v := (1-a)/2, 1-b
	src := NewDense(4, 4, []float64{
		0, 0, 0, 0,
		k, -2, 0, 3,
		0, 0, 0, 0,
		0, 0, h, -1,
	})
	storage := NewDense(6, 8, nil)
	for i := range storage.mat.Data {
		storage.mat.Data[i] = 17
	}
	dst := storage.Slice(1, 5, 2, 6).(*Dense)
	dst.Copy(src)
	dst.Exp(dst)
	checkExpInput(t, dst, []float64{
		1, 0, 0, 0,
		k * u, a, 3 * h * (v - u), 3 * (b - a),
		0, 0, 1, 0,
		0, 0, h * v, b,
	})
	for i := range 6 {
		for j := range 8 {
			if i >= 1 && i < 5 && j >= 2 && j < 6 {
				continue
			}
			if storage.At(i, j) != 17 {
				t.Fatalf("write outside receiver at (%d,%d)", i, j)
			}
		}
	}
}

func TestDenseExpDrivenPair(t *testing.T) {
	const h = 0x1p100
	a := NewDense(3, 3, []float64{-1, 4, h, -1, -1, 0, 0, 0, 0})
	s, c := math.Sincos(2)
	s *= math.Exp(-1)
	c *= math.Exp(-1)
	var got Dense
	got.Exp(a)
	checkExpInput(t, &got, []float64{
		c, 2 * s, h * (1 - c + 2*s) / 5,
		-s / 2, c, h * (c - 1 + s/2) / 5,
		0, 0, 1,
	})
}

func checkExpInput(t *testing.T, m *Dense, want []float64) {
	t.Helper()
	n, _ := m.Dims()
	for i, w := range want {
		v := m.At(i/n, i%n)
		if !(math.Abs(v-w) <= 4e-14*math.Abs(w)) {
			t.Errorf("(%d,%d): got %.17g, want %.17g", i/n, i%n, v, w)
		}
	}
}

func TestDenseExpMixedInput(t *testing.T) {
	for _, d := range []float64{0, -1, -20} {
		const h, l = 0x1p1023, -0x1p-1000
		a := NewDense(3, 3, []float64{
			0, 0, 0,
			h, d, 0,
			l, 0, d,
		})
		f := 1.
		if d != 0 {
			f = math.Expm1(d) / d
		}
		var dst Dense
		dst.Exp(a)
		checkExpInput(t, &dst, []float64{
			1, 0, 0,
			h * f, math.Exp(d), 0,
			l * f, 0, math.Exp(d),
		})
		b := NewDense(3, 3, []float64{
			d, 0, h,
			0, d, l,
			0, 0, 0,
		})
		dst.Exp(b)
		checkExpInput(t, &dst, []float64{
			math.Exp(d), 0, h * f,
			0, math.Exp(d), l * f,
			0, 0, 1,
		})
	}
}

func TestDenseExpZeroRow(t *testing.T) {
	for _, p := range [][2]float64{{-1.8, 1.75}, {-4, 4}, {-20, 16}} {
		x, h := p[0], p[1]
		var dst Dense
		a := NewDense(2, 2, []float64{0, h, 0, x})
		dst.Exp(a.T())
		checkExpInput(t, &dst, []float64{1, 0, h * math.Expm1(x) / x, math.Exp(x)})
	}
}

func TestDenseExpInputGuards(t *testing.T) {
	a := NewDense(2, 2, []float64{0, 16, -1. / 16, 0})
	var dst Dense
	dst.Exp(a)
	s, c := math.Sincos(1)
	checkExpInput(t, &dst, []float64{c, 16 * s, -s / 16, c})
	// Test the norm before separating the last column.
	x := math.MaxFloat64
	b := NewDense(3, 3, []float64{-1, 0, x, 0, -1, x, 0, 0, 0})
	b.Exp(b)
	checkAllNaN(t, "overflowed input column", b)
}

func TestDenseExpInputScaling(t *testing.T) {
	const theta = 5.4
	for _, test := range []struct {
		state, input float64
		separate     bool
	}{
		{2, 5, false},
		{10, 6, false},
		{52, 65, false},
		{theta * 8, 65, true},
		{math.Nextafter(theta*8, math.Inf(1)), 65, false},
		{52, 0x1p80, true},
	} {
		a := NewDense(2, 2, []float64{-test.state, test.input, 0, 0})
		cols := expInputColumns(a.mat, a.Norm(1), theta)
		separate := len(cols) > 0
		if separate {
			putInts(cols)
		}
		if separate != test.separate {
			t.Errorf("state=%g input=%g: separate=%t want %t", test.state, test.input, separate, test.separate)
		}
	}
}
