// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

// Float64 and Float32 describe the NEON kernels, which every ARM64 CPU can run.
var (
	Float64 = Shape{MR: 8, Lanes: 2}
	Float32 = Shape{MR: 8, Lanes: 4}
)

// Dkernel adds the product of the packed panels a and b to the MR×nr tile at c.
// The caller must ensure that a holds MR*k, b holds k*nr and c holds
// (MR-1)*ldc+nr elements, and that nr is one, two or three times Lanes.
func Dkernel(nr, k int, a, b, c *float64, ldc int) {
	switch nr {
	case 6:
		dkernel8x6NEON(uintptr(k), a, b, c, uintptr(ldc))
	case 4:
		dkernel8x4NEON(uintptr(k), a, b, c, uintptr(ldc))
	case 2:
		dkernel8x2NEON(uintptr(k), a, b, c, uintptr(ldc))
	default:
		panic("gemm: bad tile width")
	}
}

// Skernel adds the product of the packed panels a and b to the MR×nr tile at c.
// The caller must ensure that a holds MR*k, b holds k*nr and c holds
// (MR-1)*ldc+nr elements, and that nr is one, two or three times Lanes.
func Skernel(nr, k int, a, b, c *float32, ldc int) {
	switch nr {
	case 12:
		skernel8x12NEON(uintptr(k), a, b, c, uintptr(ldc))
	case 8:
		skernel8x8NEON(uintptr(k), a, b, c, uintptr(ldc))
	case 4:
		skernel8x4NEON(uintptr(k), a, b, c, uintptr(ldc))
	default:
		panic("gemm: bad tile width")
	}
}

//go:noescape
func dkernel8x6NEON(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel8x4NEON(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel8x2NEON(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func skernel8x12NEON(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel8x8NEON(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel8x4NEON(k uintptr, a, b, c *float32, ldc uintptr)
