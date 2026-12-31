// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// detectCaches reads the cache sizes of the first CPU from sysfs. ARM64
// programs cannot read the cache registers themselves.
func detectCaches() (c Cache) {
	for i := range 8 {
		dir := fmt.Sprintf("/sys/devices/system/cpu/cpu0/cache/index%d/", i)
		kind, err := os.ReadFile(dir + "type")
		if err != nil {
			break
		}
		if strings.TrimSpace(string(kind)) == "Instruction" {
			continue
		}
		level, _ := os.ReadFile(dir + "level")
		text, _ := os.ReadFile(dir + "size")
		size := parseSize(strings.TrimSpace(string(text)))
		switch strings.TrimSpace(string(level)) {
		case "1":
			c.L1 = size
		case "2":
			c.L2 = size
		case "3":
			c.L3 = size
		}
	}
	return c
}

// parseSize parses a size such as 64K. It returns zero if s is malformed.
func parseSize(s string) int {
	unit := 1
	switch {
	case strings.HasSuffix(s, "K"):
		unit = 1 << 10
	case strings.HasSuffix(s, "M"):
		unit = 1 << 20
	}
	if unit > 1 {
		s = s[:len(s)-1]
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0
	}
	return n * unit
}
