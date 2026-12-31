// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

// detectCaches reads the deterministic cache parameters, which Intel and AMD
// report in the same format in different leaves.
func detectCaches() Cache {
	if maxLeaf, _, _, _ := cpuid(0, 0); maxLeaf >= 4 {
		if c := cachesFromLeaf(4); c.L1 > 0 {
			return c
		}
	}
	const amdLeaf = 0x8000001d
	if maxLeaf, _, _, _ := cpuid(0x80000000, 0); maxLeaf >= amdLeaf {
		if _, _, c, _ := cpuid(0x80000001, 0); c&(1<<22) != 0 { // topology extensions
			return cachesFromLeaf(amdLeaf)
		}
	}
	return Cache{}
}

func cachesFromLeaf(leaf uint32) (c Cache) {
	for i := range uint32(8) {
		a, b, sets, _ := cpuid(leaf, i)
		kind := a & 0x1f
		if kind == 0 {
			break
		}
		if kind == 2 { // instruction cache
			continue
		}
		ways, partitions, line := int(b>>22)+1, int(b>>12&0x3ff)+1, int(b&0xfff)+1
		size := ways * partitions * line * (int(sets) + 1)
		switch a >> 5 & 7 {
		case 1:
			c.L1 = size
		case 2:
			c.L2 = size
		case 3:
			c.L3 = size
		}
	}
	return c
}
