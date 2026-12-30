// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !amd64 && go1.28 && goexperiment.simdstable && !safe && !noasm && !gccgo

package f64

func normShortHardwareAvailableSIMD() bool             { return false }
func l2NormShortNativeSIMD(x []float64) float64        { return l2NormUnitaryScalar(x) }
func l2DistanceShortNativeSIMD(x, y []float64) float64 { return l2DistanceUnitaryScalar(x, y) }
