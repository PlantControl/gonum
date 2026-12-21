// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mat

import (
	"math"
	"testing"
)

func TestDenseExpUnreachable(t *testing.T) {
	// Rows 1 and 3 depend only on states 1 and 3. A pivot in the Padé
	// solve can introduce a spurious coupling before the input is applied.
	a := NewDense(5, 5, []float64{
		-.5, 1, 0, 0, -.5,
		0, 0, 0, 1, 0,
		.5, 1, -2, 0, -1,
		0, 0, 0, -.5, 0,
		.5, 1, 0, 0, -.5,
	})
	for _, h := range []float64{0, 1, 0x1p80, -0x1p512} {
		n := 5
		if h != 0 {
			n++
		}
		w := NewDense(n+2, n+3, nil)
		x := w.Slice(1, n+1, 1, n+1).(*Dense)
		x.Copy(a)
		if h != 0 {
			x.Set(0, 5, h)
		}
		x.Exp(x)
		for _, i := range []int{1, 3} {
			for j := range n {
				if j != 1 && j != 3 && x.At(i, j) != 0 {
					t.Errorf("h=%g: got (%d,%d)=%g, want zero", h, i, j, x.At(i, j))
				}
			}
		}
		if x.At(1, 1) != 1 || x.At(3, 1) != 0 || !(math.Abs(x.At(1, 3)+2*math.Expm1(-.5)) < 1e-14) {
			t.Errorf("h=%g: integrator block %v", h, Formatted(x))
		}
		if h != 0 {
			s, c := math.Sincos(.5)
			for i, want := range map[int]float64{0: 1 + math.Exp(-.5)*(s-c), 4: 1 - math.Exp(-.5)*(s+c)} {
				if got := x.At(i, 5) / h; !(math.Abs(got-want) < 1e-14) {
					t.Errorf("h=%g: row %d got %g, want %g", h, i, got, want)
				}
			}
		}
		if h == 0 {
			var y Dense
			y.Exp(a.T())
			if !EqualApprox(x.T(), &y, 1e-14) {
				t.Error("transpose mismatch")
			}
		}
	}
}

func TestDenseExpStructuralPole(t *testing.T) {
	a := NewDense(7, 7, []float64{
		-.5, 1, 0, 0, -.5, 0, -1,
		0, 0, 0, 1, 0, .5, 2,
		.5, 1, -2, 0, -1, 0, 0,
		0, 0, 0, -.5, 0, .5, .5,
		.5, 1, 0, 0, -.5, 1, 2,
		0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0,
	})
	var dst Dense
	dst.Exp(a)
	for _, j := range []int{0, 2, 4} {
		if dst.At(1, j) != 0 || dst.At(3, j) != 0 {
			t.Errorf("spurious state coupling in column %d: %g %g", j, dst.At(1, j), dst.At(3, j))
		}
	}
	if dst.At(1, 1) != 1 || dst.At(3, 1) != 0 {
		t.Errorf("lost structural pole %v", Formatted(&dst))
	}
}

func TestDenseExpLongPaths(t *testing.T) {
	// Put a pivot and a tiny two-edge path in separate blocks spanning
	// more than one machine word. The tiny coupling is real.
	const n = 68
	const tiny = 0x1p-800
	a := NewDense(n, n, nil)
	a.Set(0, 0, -.5)
	a.Set(0, 1, 1)
	a.Set(0, 66, -.5)
	a.Set(1, 63, 1)
	a.Set(2, 0, .5)
	a.Set(2, 1, 1)
	a.Set(2, 2, -2)
	a.Set(2, 66, -1)
	a.Set(63, 63, -.5)
	a.Set(66, 0, .5)
	a.Set(66, 1, 1)
	a.Set(66, 66, -.5)
	a.Set(0, 67, 0x1p80)
	a.Set(65, 3, tiny)
	a.Set(3, 3, -1)
	a.Set(3, 64, .5)
	a.Set(64, 61, 1)
	var got Dense
	got.Exp(a)
	if x := got.At(1, 67); x != 0 {
		t.Errorf("spurious input %g", x)
	}
	if x, want := got.At(65, 64)/tiny, 0.5/math.E; !(math.Abs(x-want) < 1e-14) {
		t.Errorf("scaled coupling got %g, want %g", x, want)
	}
}
