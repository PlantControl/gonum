// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

package gemm

func cpuid(eax, ecx uint32) (a, b, c, d uint32)
func xgetbv0() uint32

type level int

const (
	levelNone level = iota
	levelAVX2
	levelAVX512
)

var cpuLevel = detect()

// Float64 and Float32 describe the kernels that this CPU can run.
var (
	Float64 = shape(cpuLevel, 8)
	Float32 = shape(cpuLevel, 4)
)

func shape(l level, size int) Shape {
	switch l {
	case levelAVX512:
		return Shape{MR: 8, Lanes: 64 / size}
	case levelAVX2:
		return Shape{MR: 4, Lanes: 32 / size}
	}
	return Shape{}
}

// detect reports which kernels the CPU and the operating system support.
func detect() level {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return levelNone
	}
	const (
		fma     = 1 << 12 // CPUID.1:ECX
		osxsave = 1 << 27
		avx     = 1 << 28
		avx2    = 1 << 5 // CPUID.(7,0):EBX
		avx512f = 1 << 16
		ymm     = 0x06 // XCR0 state components
		zmm     = 0xe6
	)
	_, _, c, _ := cpuid(1, 0)
	if c&(fma|osxsave|avx) != fma|osxsave|avx {
		return levelNone
	}
	state := xgetbv0()
	_, b, _, _ := cpuid(7, 0)
	switch {
	case state&zmm == zmm && b&avx512f != 0:
		return levelAVX512
	case state&ymm == ymm && b&avx2 != 0:
		return levelAVX2
	}
	return levelNone
}

// Dkernel adds the product of the packed panels a and b to the MR×nr tile at c.
// The caller must ensure that a holds MR*k, b holds k*nr and c holds
// (MR-1)*ldc+nr elements, and that nr is one, two or three times Lanes.
func Dkernel(nr, k int, a, b, c *float64, ldc int) {
	if cpuLevel == levelAVX512 {
		switch nr {
		case 24:
			dkernel8x24AVX512(uintptr(k), a, b, c, uintptr(ldc))
		case 16:
			dkernel8x16AVX512(uintptr(k), a, b, c, uintptr(ldc))
		case 8:
			dkernel8x8AVX512(uintptr(k), a, b, c, uintptr(ldc))
		default:
			panic("gemm: bad tile width")
		}
		return
	}
	switch nr {
	case 12:
		dkernel4x12AVX2(uintptr(k), a, b, c, uintptr(ldc))
	case 8:
		dkernel4x8AVX2(uintptr(k), a, b, c, uintptr(ldc))
	case 4:
		dkernel4x4AVX2(uintptr(k), a, b, c, uintptr(ldc))
	default:
		panic("gemm: bad tile width")
	}
}

// Skernel adds the product of the packed panels a and b to the MR×nr tile at c.
// The caller must ensure that a holds MR*k, b holds k*nr and c holds
// (MR-1)*ldc+nr elements, and that nr is one, two or three times Lanes.
func Skernel(nr, k int, a, b, c *float32, ldc int) {
	if cpuLevel == levelAVX512 {
		switch nr {
		case 48:
			skernel8x48AVX512(uintptr(k), a, b, c, uintptr(ldc))
		case 32:
			skernel8x32AVX512(uintptr(k), a, b, c, uintptr(ldc))
		case 16:
			skernel8x16AVX512(uintptr(k), a, b, c, uintptr(ldc))
		default:
			panic("gemm: bad tile width")
		}
		return
	}
	switch nr {
	case 24:
		skernel4x24AVX2(uintptr(k), a, b, c, uintptr(ldc))
	case 16:
		skernel4x16AVX2(uintptr(k), a, b, c, uintptr(ldc))
	case 8:
		skernel4x8AVX2(uintptr(k), a, b, c, uintptr(ldc))
	default:
		panic("gemm: bad tile width")
	}
}

//go:noescape
func dkernel8x24AVX512(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel8x16AVX512(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel8x8AVX512(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel4x12AVX2(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel4x8AVX2(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func dkernel4x4AVX2(k uintptr, a, b, c *float64, ldc uintptr)

//go:noescape
func skernel8x48AVX512(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel8x32AVX512(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel8x16AVX512(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel4x24AVX2(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel4x16AVX2(k uintptr, a, b, c *float32, ldc uintptr)

//go:noescape
func skernel4x8AVX2(k uintptr, a, b, c *float32, ldc uintptr)
