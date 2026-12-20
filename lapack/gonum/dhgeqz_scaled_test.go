// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/lapack"
)

// The leading entry sets the global scale. The trailing block's
// eigenvalues are s times the roots of (x-1)(x²+1) or (x-1)(x²-3x+3).
func TestDhgeqzScaledActiveBlock(t *testing.T) {
	for _, tc := range []struct {
		lead, s float64
		split   bool
	}{
		{1, 0x1p-560, false}, {1, 0x1p-750, false}, {0x1p400, 0x1p-400, false}, {0x1p1000, 1, false},
		{1, 0x1p-48, true}, {1, 0x1p-230, true}, {1, 0x1p-1000, true},
	} {
		for _, ld := range []int{4, 7} {
			for _, job := range []lapack.SchurJob{lapack.EigenvaluesOnly, lapack.EigenvaluesAndSchur} {
				t.Run(fmt.Sprintf("lead=%g/s=%g/ld=%d/job=%c", tc.lead, tc.s, ld, job), func(t *testing.T) {
					const n = 4
					size := (n-1)*ld + n
					h, b := make([]float64, size), make([]float64, size)
					h[0] = tc.lead
					block := [3][3]float64{{1, 0, 0}, {1, 0, -1}, {0, 1, 0}}
					want := []complex128{1, 1i, -1i}
					if tc.split {
						block = [3][3]float64{{2, 0, -1}, {1, 1, -1}, {0, 1, 1}}
						w := complex(1.5, math.Sqrt(3)/2)
						want = []complex128{1, w, cmplx.Conj(w)}
					}
					for i, row := range block {
						for j, v := range row {
							h[(i+1)*ld+j+1] = tc.s * v
						}
					}
					for i := range n {
						b[i*ld+i] = 1
					}
					ar, ai, beta := make([]float64, n), make([]float64, n), make([]float64, n)
					comp := lapack.SchurNone
					var q, z []float64
					if job == lapack.EigenvaluesAndSchur {
						comp = lapack.SchurHess
						q, z = make([]float64, size), make([]float64, size)
					}
					ok := Implementation{}.Dhgeqz(job, comp, comp, n, 0, n-1, h, ld, b, ld, ar, ai, beta, q, ld, z, ld, make([]float64, n), n)
					if !ok {
						t.Fatal("QZ did not converge")
					}
					if ar[0] != tc.lead || ai[0] != 0 || beta[0] != 1 {
						t.Fatalf("leading eigenvalue (%g,%g)/%g", ar[0], ai[0], beta[0])
					}
					const tol = 256 * dlamchP
				roots:
					for i := 1; i < n; i++ {
						v := complex(ar[i]/tc.s/beta[i], ai[i]/tc.s/beta[i])
						for j, w := range want {
							if cmplx.Abs(v-w) <= tol {
								want = append(want[:j], want[j+1:]...)
								continue roots
							}
						}
						t.Fatalf("scaled eigenvalue %v, want one of %v", v, want)
					}
					if job == lapack.EigenvaluesOnly {
						return
					}
					// A global residual would also accept losing the trailing block.
					for i, row := range block {
						for j, v := range row {
							var x, y float64
							for k := 1; k < n; k++ {
								for l := 1; l < n; l++ {
									a := q[(i+1)*ld+k] * z[(j+1)*ld+l]
									x += a * (h[k*ld+l] / tc.s)
									y += a * b[k*ld+l]
								}
							}
							eye := 0.
							if i == j {
								eye = 1
							}
							if !(math.Abs(x-v) <= tol && math.Abs(y-eye) <= tol) {
								t.Fatalf("reconstructed block[%d,%d] = (%g,%g), want (%g,%g)", i, j, x, y, v, eye)
							}
						}
					}
				})
			}
		}
	}
}

func TestDhgeqzScaledDrivers(t *testing.T) {
	const n = 4
	const s = 0x1p-560
	for _, driver := range []string{"Dgges", "Dggev"} {
		t.Run(driver, func(t *testing.T) {
			// Coupling the first two coordinates keeps the balancing step
			// from isolating the large entry before QZ iteration.
			a := []float64{
				1, s, 0, 0,
				s, s, 0, 0,
				0, s, 0, -s,
				0, 0, s, 0,
			}
			b := make([]float64, n*n)
			for i := range n {
				b[i*n+i] = 1
			}
			var ar, ai, beta [n]float64
			work := make([]float64, 6*n+16)
			var ok bool
			impl := Implementation{}
			if driver == "Dgges" {
				_, ok = impl.Dgges(lapack.SchurNone, lapack.SchurNone, lapack.SortNone, nil, n, a, n, b, n, ar[:], ai[:], beta[:], nil, 1, nil, 1, work, len(work), nil)
			} else {
				ok = impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, n, a, n, b, n, ar[:], ai[:], beta[:], nil, 1, nil, 1, work, len(work))
			}
			if !ok {
				t.Fatal("QZ did not converge")
			}
			// The two real roots differ from 1 and s by O(s) relative.
			want := []complex128{1, s, s * 1i, -s * 1i}
		roots:
			for i := range n {
				v := complex(ar[i]/beta[i], ai[i]/beta[i])
				for j, w := range want {
					if cmplx.Abs(v-w) <= 256*dlamchP*cmplx.Abs(w) {
						want = append(want[:j], want[j+1:]...)
						continue roots
					}
				}
				t.Fatalf("eigenvalue %v, want one of %v", v, want)
			}
		})
	}
}

func TestDhgeqzScaledBulge(t *testing.T) {
	const n = 7
	const s = 0x1p-1021
	h := []float64{
		1, 0, 0, 0, 0, 0, 0,
		0, 3, 2, -1, -2, -3, 1,
		0, -1, 4, -3, -4, -1, 0,
		0, 0, -2, -4, 2, 2, 0,
		0, 0, 0, 3, 3, -3, 3,
		0, 0, 0, 0, -1, 3, -4,
		0, 0, 0, 0, 0, 4, 0,
	}
	for i := n; i < len(h); i++ {
		h[i] *= s
	}
	b := make([]float64, n*n)
	for i := range n {
		b[i*n+i] = 1
	}
	var ar, ai, beta [n]float64
	ok := Implementation{}.Dhgeqz(lapack.EigenvaluesOnly, lapack.SchurNone, lapack.SchurNone,
		n, 0, n-1, h, n, b, n, ar[:], ai[:], beta[:], nil, 1, nil, 1, make([]float64, n), n)
	if !ok {
		t.Fatal("QZ did not converge")
	}
	// Check the trailing block in units of s. Its unscaled determinant underflows.
	var trace complex128
	det := complex(1, 0)
	for i := 1; i < n; i++ {
		v := complex(ar[i]/s/beta[i], ai[i]/s/beta[i])
		trace += v
		det *= v
	}
	const tol = 256 * dlamchP
	if !(cmplx.Abs(trace-9) <= 9*tol && cmplx.Abs(det+2712) <= 2712*tol) {
		t.Fatalf("scaled trace %v, determinant %v, want 9 and -2712", trace, det)
	}
}
