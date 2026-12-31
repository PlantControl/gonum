// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build linux && go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package c128

import (
	"fmt"
	"math/rand/v2"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n elements that end or start at an inaccessible page.
func guarded(t *testing.T, n int, atEnd bool) []complex128 {
	page := syscall.Getpagesize()
	size := n * 16
	pages := (size + page - 1) / page
	mem, err := syscall.Mmap(-1, 0, (pages+2)*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { syscall.Munmap(mem) })
	if err := syscall.Mprotect(mem[:page], syscall.PROT_NONE); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mprotect(mem[(pages+1)*page:], syscall.PROT_NONE); err != nil {
		t.Fatal(err)
	}
	start := page
	if atEnd {
		start = (pages+1)*page - size
	}
	return unsafe.Slice((*complex128)(unsafe.Pointer(&mem[start:][:size+1][0])), n)
}

// TestKernelsGuarded compares each kernel, with and without AVX2, with plain
// loops on operands next to inaccessible pages.
func TestKernelsGuarded(t *testing.T) {
	avx := useAVX
	defer func() { useAVX = avx }()

	rnd := rand.New(rand.NewPCG(1, 1))
	const maxLen = 512
	var atStart, atEnd [3][]complex128
	for i := range atStart {
		atStart[i] = guarded(t, maxLen, false)
		atEnd[i] = guarded(t, maxLen, true)
	}
	// Small integers make every operation exact, whatever the order.
	check := func(name string, lens []int, call, want func(v [][]complex128) complex128) {
		t.Helper()
		in := make([][]complex128, len(lens))
		ref := make([][]complex128, len(lens))
		for i, n := range lens {
			in[i] = make([]complex128, n)
			for j := range in[i] {
				in[i][j] = complex(float64(rnd.IntN(9)-4), float64(rnd.IntN(9)-4))
			}
			ref[i] = append([]complex128(nil), in[i]...)
		}
		wantRet := want(ref)
		for _, use := range []bool{false, avx} {
			useAVX = use
			for _, end := range []bool{false, true} {
				v := make([][]complex128, len(lens))
				for i, n := range lens {
					if end {
						v[i] = atEnd[i][maxLen-n:]
					} else {
						v[i] = atStart[i][:n]
					}
					copy(v[i], in[i])
				}
				if got := call(v); got != wantRet {
					t.Errorf("%s AVX2=%t end=%t: unexpected result: got:%v want:%v", name, use, end, got, wantRet)
				}
				for i := range v {
					for j, got := range v[i] {
						if got != ref[i][j] {
							t.Errorf("%s AVX2=%t end=%t: unexpected operand %d element %d: got:%v want:%v", name, use, end, i, j, got, ref[i][j])
							break
						}
					}
				}
			}
		}
	}
	span := func(n, inc int) (length int, first uintptr) {
		if n == 0 {
			return 0, 0
		}
		if inc < 0 {
			return 1 - (n-1)*inc, uintptr(-(n - 1) * inc)
		}
		return 1 + (n-1)*inc, 0
	}

	const alpha = 2 - 1i
	incs := []int{1, 2, 3, -1, -2}
	for n := range 70 {
		un := uintptr(n)
		check(fmt.Sprintf("AxpyUnitary n=%d", n), []int{n, n}, func(v [][]complex128) complex128 {
			AxpyUnitary(alpha, v[0], v[1])
			return 0
		}, func(v [][]complex128) complex128 {
			for i, x := range v[0] {
				v[1][i] += alpha * x
			}
			return 0
		})
		check(fmt.Sprintf("AxpyUnitaryTo n=%d", n), []int{n, n, n}, func(v [][]complex128) complex128 {
			AxpyUnitaryTo(v[2], alpha, v[0], v[1])
			return 0
		}, func(v [][]complex128) complex128 {
			for i, x := range v[0] {
				v[2][i] = alpha*x + v[1][i]
			}
			return 0
		})
		check(fmt.Sprintf("DotuUnitary n=%d", n), []int{n, n}, func(v [][]complex128) complex128 {
			return DotuUnitary(v[0], v[1])
		}, func(v [][]complex128) complex128 {
			var sum complex128
			for i := range v[0] {
				sum += v[0][i] * v[1][i]
			}
			return sum
		})
		check(fmt.Sprintf("DotcUnitary n=%d", n), []int{n, n}, func(v [][]complex128) complex128 {
			return DotcUnitary(v[0], v[1])
		}, func(v [][]complex128) complex128 {
			var sum complex128
			for i := range v[0] {
				sum += complex(real(v[0][i]), -imag(v[0][i])) * v[1][i]
			}
			return sum
		})
		check(fmt.Sprintf("ScalUnitary n=%d", n), []int{n}, func(v [][]complex128) complex128 {
			ScalUnitary(alpha, v[0])
			return 0
		}, func(v [][]complex128) complex128 {
			for i := range v[0] {
				v[0][i] *= alpha
			}
			return 0
		})
		check(fmt.Sprintf("DscalUnitary n=%d", n), []int{n}, func(v [][]complex128) complex128 {
			DscalUnitary(2, v[0])
			return 0
		}, func(v [][]complex128) complex128 {
			for i := range v[0] {
				v[0][i] *= 2
			}
			return 0
		})
		for _, incX := range incs {
			lx, ix := span(n, incX)
			ux := uintptr(incX)
			if incX > 0 {
				check(fmt.Sprintf("ScalInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]complex128) complex128 {
					ScalInc(alpha, v[0], un, ux)
					return 0
				}, func(v [][]complex128) complex128 {
					for i := range n {
						v[0][i*incX] *= alpha
					}
					return 0
				})
				check(fmt.Sprintf("DscalInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]complex128) complex128 {
					DscalInc(2, v[0], un, ux)
					return 0
				}, func(v [][]complex128) complex128 {
					for i := range n {
						v[0][i*incX] *= 2
					}
					return 0
				})
			}
			for _, incY := range incs {
				ly, iy := span(n, incY)
				uy := uintptr(incY)
				check(fmt.Sprintf("AxpyInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]complex128) complex128 {
					AxpyInc(alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]complex128) complex128 {
					for i := range n {
						v[1][int(iy)+i*incY] += alpha * v[0][int(ix)+i*incX]
					}
					return 0
				})
				check(fmt.Sprintf("AxpyIncTo n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly, 2 * n}, func(v [][]complex128) complex128 {
					AxpyIncTo(v[2], 2, 0, alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]complex128) complex128 {
					for i := range n {
						v[2][2*i] = alpha*v[0][int(ix)+i*incX] + v[1][int(iy)+i*incY]
					}
					return 0
				})
				check(fmt.Sprintf("DotuInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]complex128) complex128 {
					return DotuInc(v[0], v[1], un, ux, uy, ix, iy)
				}, func(v [][]complex128) complex128 {
					var sum complex128
					for i := range n {
						sum += v[0][int(ix)+i*incX] * v[1][int(iy)+i*incY]
					}
					return sum
				})
				check(fmt.Sprintf("DotcInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]complex128) complex128 {
					return DotcInc(v[0], v[1], un, ux, uy, ix, iy)
				}, func(v [][]complex128) complex128 {
					var sum complex128
					for i := range n {
						sum += complex(real(v[0][int(ix)+i*incX]), -imag(v[0][int(ix)+i*incX])) * v[1][int(iy)+i*incY]
					}
					return sum
				})
			}
		}
	}
}
