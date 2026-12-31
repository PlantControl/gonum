// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build amd64 && !noasm && !safe && !gccgo

package f64

import (
	"fmt"
	"math"
	"testing"
)

// A zero increment follows the documented empty loop and returns positive zero.
func TestL1NormIncRepairZeroStrideDocumented(t *testing.T) {
	values := []struct {
		name  string
		value float64
	}{
		{"positive-zero", 0}, {"negative-zero", math.Copysign(0, -1)},
		{"positive-dyadic", 2.5}, {"negative-dyadic", -2.5},
		{"positive-inf", math.Inf(1)}, {"negative-inf", math.Inf(-1)},
		{"nan", math.NaN()}, {"subnormal", math.SmallestNonzeroFloat64},
	}
	for _, n := range []int{1, 2, 7, 8, 9, 16, 17, 65} {
		for _, value := range values {
			t.Run(fmt.Sprintf("n=%d/%s", n, value.name), func(t *testing.T) {
				storage, x := l1IncRepairStorage([]float64{value.value}, 0)
				before := l1IncRepairBits(storage)
				want := float64(0)
				got := L1NormInc(x, n, 0)
				l1IncRepairCheck(t, storage, before, got, want)
			})
		}
	}
}
