// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

import "syscall"

// detectCaches returns the cache sizes of the performance cores.
func detectCaches() Cache {
	return Cache{
		L1: sysctlInt("hw.perflevel0.l1dcachesize"),
		L2: sysctlInt("hw.perflevel0.l2cachesize"),
	}
}

// sysctlInt returns a little-endian integer, or zero if there is none.
// syscall.Sysctl removes one zero byte from the end, which does not matter here.
func sysctlInt(name string) int {
	s, err := syscall.Sysctl(name)
	if err != nil || len(s) > 8 {
		return 0
	}
	var v uint64
	for i := range len(s) {
		v |= uint64(s[i]) << (8 * i)
	}
	return int(v)
}
