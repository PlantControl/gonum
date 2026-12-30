// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build netlib && darwin && cgo

package netlib

/*
#cgo CFLAGS: -I/opt/homebrew/opt/lapack/include
#cgo LDFLAGS: -L/opt/homebrew/opt/lapack/lib -Wl,-rpath,/opt/homebrew/opt/lapack/lib -llapack
#include <lapack.h>

extern void dlartg_(double*, double*, double*, double*, double*);
extern void dlasv2_(double*, double*, double*, double*, double*, double*,
	double*, double*, double*);

static double run_dlapy2(double x, double y) {
	return LAPACK_dlapy2(&x, &y);
}

static double run_dlange(char norm, lapack_int m, lapack_int n, double *a,
		lapack_int lda, double *work) {
	return LAPACK_dlange(&norm, &m, &n, a, &lda, work);
}

static void run_dlartg(double f, double g, double *cs, double *sn, double *r) {
	dlartg_(&f, &g, cs, sn, r);
}

static void run_dlasv2(double f, double g, double h, double *ssmin,
		double *ssmax, double *snr, double *csr, double *snl, double *csl) {
	dlasv2_(&f, &g, &h, ssmin, ssmax, snr, csr, snl, csl);
}

static void run_dlassq(lapack_int n, double *x, lapack_int incx,
		double *scale, double *sumsq) {
	LAPACK_dlassq(&n, x, &incx, scale, sumsq);
}

static double run_dlanhs(char norm, lapack_int n, double *a, lapack_int lda,
		double *work) {
	return LAPACK_dlanhs(&norm, &n, a, &lda, work);
}
*/
import "C"

func Dlapy2(x, y float64) float64 {
	return float64(C.run_dlapy2(C.double(x), C.double(y)))
}

// Dlange computes a matrix norm of a column-major matrix.
func Dlange(norm byte, m, n int, a []float64, lda int, work []float64) float64 {
	return float64(C.run_dlange(C.char(norm), C.lapack_int(m), C.lapack_int(n),
		doublePtr(a), C.lapack_int(lda), doublePtr(work)))
}

func Dlartg(f, g float64) (cs, sn, r float64) {
	var ccs, csn, cr C.double
	C.run_dlartg(C.double(f), C.double(g), &ccs, &csn, &cr)
	return float64(ccs), float64(csn), float64(cr)
}

func Dlasv2(f, g, h float64) (ssmin, ssmax, snr, csr, snl, csl float64) {
	var cmin, cmax, crs, crc, cls, clc C.double
	C.run_dlasv2(C.double(f), C.double(g), C.double(h), &cmin, &cmax, &crs, &crc, &cls, &clc)
	return float64(cmin), float64(cmax), float64(crs), float64(crc), float64(cls), float64(clc)
}

func Dlassq(n int, x []float64, incx int, scale, sumsq float64) (float64, float64) {
	cscale, csumsq := C.double(scale), C.double(sumsq)
	C.run_dlassq(C.lapack_int(n), doublePtr(x), C.lapack_int(incx), &cscale, &csumsq)
	return float64(cscale), float64(csumsq)
}

// Dlanhs computes a norm of a column-major upper Hessenberg matrix.
func Dlanhs(norm byte, n int, a []float64, lda int, work []float64) float64 {
	return float64(C.run_dlanhs(C.char(norm), C.lapack_int(n), doublePtr(a),
		C.lapack_int(lda), doublePtr(work)))
}
