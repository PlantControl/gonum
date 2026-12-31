// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

// DpackRows packs MR rows of a, multiplied by alpha, into a panel, for as many of
// the k columns as fill whole vectors. It returns their number and whether any
// packed element is zero. The caller must ensure that a holds (MR-1)*lda+k and
// dst holds MR*k elements.
func DpackRows(k int, a *float64, lda int, dst *float64, alpha float64) (done int, zero bool) {
	return k &^ 1, dpackRows8NEON(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// DpackCols packs k rows of MR elements of a, multiplied by alpha, into a panel,
// and reports whether any packed element is zero. The caller must ensure that a
// holds (k-1)*lda+MR and dst holds MR*k elements.
func DpackCols(k int, a *float64, lda int, dst *float64, alpha float64) (zero bool) {
	return dpackCols8NEON(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// SpackRows packs MR rows of a, multiplied by alpha, into a panel, for as many of
// the k columns as fill whole vectors. It returns their number and whether any
// packed element is zero. The caller must ensure that a holds (MR-1)*lda+k and
// dst holds MR*k elements.
func SpackRows(k int, a *float32, lda int, dst *float32, alpha float32) (done int, zero bool) {
	return k &^ 3, spackRows8NEON(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// SpackCols packs k rows of MR elements of a, multiplied by alpha, into a panel,
// and reports whether any packed element is zero. The caller must ensure that a
// holds (k-1)*lda+MR and dst holds MR*k elements.
func SpackCols(k int, a *float32, lda int, dst *float32, alpha float32) (zero bool) {
	return spackCols8NEON(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

//go:noescape
func dpackRows8NEON(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func dpackCols8NEON(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func spackRows8NEON(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)

//go:noescape
func spackCols8NEON(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)
