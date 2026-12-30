// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && !safe && !noasm && !gccgo

package gonum

import (
	"runtime"
	"simd"
)

const useGEMMSIMD = runtime.GOARCH == "arm64"

func gemmSIMDHardware() bool {
	return useGEMMSIMD && !simd.Emulated()
}
