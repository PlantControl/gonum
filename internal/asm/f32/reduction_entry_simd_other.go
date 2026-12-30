// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !amd64 && go1.28 && goexperiment.simdstable && !safe && !noasm && !gccgo

package f32

func DotUnitarySIMD(x, y []float32) float32 { return dotUnitaryPortableEntrySIMD(x, y) }
func SumSIMD(x []float32) float32           { return sumPortableEntrySIMD(x) }
