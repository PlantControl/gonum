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
	if cpuLevel == levelAVX512 {
		return k &^ 7, dpackRows8AVX512(uintptr(k), a, uintptr(lda), dst, alpha) != 0
	}
	return k &^ 3, dpackRows4AVX2(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// DpackCols packs k rows of MR elements of a, multiplied by alpha, into a panel,
// and reports whether any packed element is zero. The caller must ensure that a
// holds (k-1)*lda+MR and dst holds MR*k elements.
func DpackCols(k int, a *float64, lda int, dst *float64, alpha float64) (zero bool) {
	if cpuLevel == levelAVX512 {
		return dpackCols8AVX512(uintptr(k), a, uintptr(lda), dst, alpha) != 0
	}
	return dpackCols4AVX2(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// SpackRows packs MR rows of a, multiplied by alpha, into a panel, for as many of
// the k columns as fill whole vectors. It returns their number and whether any
// packed element is zero. The caller must ensure that a holds (MR-1)*lda+k and
// dst holds MR*k elements.
func SpackRows(k int, a *float32, lda int, dst *float32, alpha float32) (done int, zero bool) {
	if cpuLevel == levelAVX512 {
		return k &^ 7, spackRows8AVX512(uintptr(k), a, uintptr(lda), dst, alpha) != 0
	}
	return k &^ 7, spackRows4AVX2(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

// SpackCols packs k rows of MR elements of a, multiplied by alpha, into a panel,
// and reports whether any packed element is zero. The caller must ensure that a
// holds (k-1)*lda+MR and dst holds MR*k elements.
func SpackCols(k int, a *float32, lda int, dst *float32, alpha float32) (zero bool) {
	if cpuLevel == levelAVX512 {
		return spackCols8AVX512(uintptr(k), a, uintptr(lda), dst, alpha) != 0
	}
	return spackCols4AVX2(uintptr(k), a, uintptr(lda), dst, alpha) != 0
}

//go:noescape
func dpackRows8AVX512(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func dpackRows4AVX2(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func dpackCols8AVX512(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func dpackCols4AVX2(k uintptr, a *float64, lda uintptr, dst *float64, alpha float64) (zero uint32)

//go:noescape
func spackRows8AVX512(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)

//go:noescape
func spackRows4AVX2(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)

//go:noescape
func spackCols8AVX512(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)

//go:noescape
func spackCols4AVX2(k uintptr, a *float32, lda uintptr, dst *float32, alpha float32) (zero uint32)
