// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gemm

import "testing"

func TestCaches(t *testing.T) {
	c := Caches()
	t.Logf("L1 %d KiB, L2 %d KiB, L3 %d KiB", c.L1>>10, c.L2>>10, c.L3>>10)
	if c.L1 < 4<<10 || c.L1 > 4<<20 || c.L2 < c.L1 || c.L3 != 0 && c.L3 < c.L2 {
		t.Errorf("implausible cache sizes %+v", c)
	}
}

func TestBlocking(t *testing.T) {
	sizes := []int{1, 7, 8, 9, 100, 191, 192, 193, 257, 383, 385, 513, 1000, 6145, 20000}
	for _, c := range []Cache{{L1: 32 << 10, L2: 256 << 10, L3: 8 << 20}, {L1: 48 << 10, L2: 2 << 20, L3: 260 << 20}, {L1: 128 << 10, L2: 12 << 20}, {L1: 1, L2: 1}} {
		for _, s := range []Shape{{MR: 8, Lanes: 2}, {MR: 4, Lanes: 4}, {MR: 8, Lanes: 16}} {
			for _, m := range sizes {
				for _, n := range sizes {
					for _, k := range sizes {
						b := s.Blocking(c, 8, m, n, k)
						if b.Rows <= 0 || b.Rows%s.MR != 0 || b.Rows > maxRows ||
							b.Depth <= 0 || b.Depth > maxDepth ||
							b.Cols <= 0 || b.Cols%s.NR() != 0 || b.Cols > maxCols {
							t.Fatalf("%+v %+v m=%d n=%d k=%d: bad blocks %+v", c, s, m, n, k, b)
						}
						if k > b.Depth && k%b.Depth != 0 && k%b.Depth < b.Depth/2 && k < 4*b.Depth {
							t.Errorf("%+v %+v k=%d: last block of depth %d is too thin", c, s, k, b.Depth)
						}
					}
				}
			}
		}
	}
}
