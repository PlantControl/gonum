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

// checkDhgeqzSchurIdentity runs Dhgeqz on the pair (H, I) and checks that
// H = Q*S*Zᵀ, I = Q*P*Zᵀ, and that Q and Z are orthogonal.
func checkDhgeqzSchurIdentity(t *testing.T, n int, h []float64) (alphar, alphai, beta []float64) {
	t.Helper()
	s := append([]float64(nil), h...)
	p := make([]float64, n*n)
	for i := range n {
		p[i*n+i] = 1
	}
	q, z := make([]float64, n*n), make([]float64, n*n)
	alphar, alphai, beta = make([]float64, n), make([]float64, n), make([]float64, n)
	ok := Implementation{}.Dhgeqz(lapack.EigenvaluesAndSchur, lapack.SchurHess, lapack.SchurHess,
		n, 0, n-1, s, n, p, n, alphar, alphai, beta, q, n, z, n, make([]float64, n), n)
	if !ok {
		t.Fatalf("QZ did not converge for H = %v", h)
	}
	var norm float64
	for _, v := range h {
		norm = math.Hypot(norm, v)
	}
	const tol = 256 * dlamchP
	for i := range n {
		for j := range n {
			var hij, tij, qq, zz float64
			for k := range n {
				qq += q[k*n+i] * q[k*n+j]
				zz += z[k*n+i] * z[k*n+j]
				for l := range n {
					hij += q[i*n+k] * s[k*n+l] * z[j*n+l]
					tij += q[i*n+k] * p[k*n+l] * z[j*n+l]
				}
			}
			eye := 0.0
			if i == j {
				eye = 1
			}
			if !(math.Abs(hij-h[i*n+j]) <= tol*norm && math.Abs(tij-eye) <= tol &&
				math.Abs(qq-eye) <= tol && math.Abs(zz-eye) <= tol) {
				t.Fatalf("invalid Schur form at [%d,%d] for H = %v", i, j, h)
			}
		}
	}
	return alphar, alphai, beta
}

// TestDhgeqzSmallHessenberg covers every 3×3 upper Hessenberg matrix with
// entries -1, 0 and 1.
func TestDhgeqzSmallHessenberg(t *testing.T) {
	const n = 3
	h := make([]float64, n*n)
	for k := range 6561 { // 3^8
		for i := range h {
			if i == 2*n {
				continue
			}
			h[i] = float64(k%3 - 1)
			k /= 3
		}
		checkDhgeqzSchurIdentity(t, n, h)
	}
}

// TestDhgeqzShiftedCyclic uses H = scale*(c*I + s*C), where C is the cyclic
// permutation and c, s are ±1. Its eigenvalues are scale*(c + s*ω) over the
// n-th roots of unity ω. The first exceptional shift can equal scale*c, which
// leaves an orthogonal matrix that the sweep reproduces up to signs.
func TestDhgeqzShiftedCyclic(t *testing.T) {
	for n := 3; n <= 8; n++ {
		for _, scale := range []float64{0x1p-300, 1, 0x1p300} {
			for _, c := range []float64{-1, 1} {
				for _, s := range []float64{-1, 1} {
					t.Run(fmt.Sprintf("n=%d/scale=%g/c=%g/s=%g", n, scale, c, s), func(t *testing.T) {
						h := make([]float64, n*n)
						for i := range n {
							h[i*n+i] = scale * c
							h[i*n+(i+n-1)%n] = scale * s
						}
						ar, ai, beta := checkDhgeqzSchurIdentity(t, n, h)
						want := make([]complex128, n)
						for k := range want {
							want[k] = complex(c, 0) + complex(s, 0)*cmplx.Rect(1, 2*math.Pi*float64(k)/float64(n))
						}
						const tol = 256 * dlamchP
					roots:
						for i := range n {
							v := complex(ar[i]/scale/beta[i], ai[i]/scale/beta[i])
							for j, w := range want {
								if cmplx.Abs(v-w) <= tol {
									want = append(want[:j], want[j+1:]...)
									continue roots
								}
							}
							t.Fatalf("eigenvalue %v, want one of %v", v, want)
						}
					})
				}
			}
		}
	}
}
