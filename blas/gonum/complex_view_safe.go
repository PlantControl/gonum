// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build safe

package gonum

// The packed kernels, which need these views, are not in safe builds.

func realView128(x []complex128) []float64 { panic("unreachable") }

func realView64(x []complex64) []float32 { panic("unreachable") }

func complexView128(x []float64) []complex128 { panic("unreachable") }

func complexView64(x []float32) []complex64 { panic("unreachable") }
