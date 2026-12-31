// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build linux && go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f32

import (
	"fmt"
	"math/rand/v2"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n elements that end or start at an inaccessible page.
func guarded(t *testing.T, n int, atEnd bool) []float32 {
	page := syscall.Getpagesize()
	size := n * 4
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
	return unsafe.Slice((*float32)(unsafe.Pointer(&mem[start:][:size+1][0])), n)
}

// TestKernelsGuarded compares each kernel, with and without AVX2, with plain
// loops on operands next to inaccessible pages.
func TestKernelsGuarded(t *testing.T) {
	avx := useAVX
	defer func() { useAVX = avx }()

	rnd := rand.New(rand.NewPCG(1, 1))
	const maxLen = 512
	var atStart, atEnd [3][]float32
	for i := range atStart {
		atStart[i] = guarded(t, maxLen, false)
		atEnd[i] = guarded(t, maxLen, true)
	}
	// Small powers of two make every operation exact, whatever the order.
	check := func(name string, lens []int, call, want func(v [][]float32) float64) {
		t.Helper()
		in := make([][]float32, len(lens))
		ref := make([][]float32, len(lens))
		for i, n := range lens {
			in[i] = make([]float32, n)
			for j := range in[i] {
				in[i][j] = float32(int(1)<<rnd.IntN(3)) * float32(1-2*rnd.IntN(2))
			}
			ref[i] = append([]float32(nil), in[i]...)
		}
		wantRet := want(ref)
		for _, use := range []bool{false, avx} {
			useAVX = use
			for _, end := range []bool{false, true} {
				v := make([][]float32, len(lens))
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

	const alpha = -2
	incs := []int{1, 2, 3, -1, -2}
	for n := range 70 {
		un := uintptr(n)
		check(fmt.Sprintf("AxpyUnitary n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			AxpyUnitary(alpha, v[0], v[1])
			return 0
		}, func(v [][]float32) float64 {
			for i, x := range v[0] {
				v[1][i] += alpha * x
			}
			return 0
		})
		check(fmt.Sprintf("AxpyUnitaryTo n=%d", n), []int{n, n, n}, func(v [][]float32) float64 {
			AxpyUnitaryTo(v[2], alpha, v[0], v[1])
			return 0
		}, func(v [][]float32) float64 {
			for i, x := range v[0] {
				v[2][i] = alpha*x + v[1][i]
			}
			return 0
		})
		check(fmt.Sprintf("DotUnitary n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			return float64(DotUnitary(v[0], v[1]))
		}, func(v [][]float32) float64 {
			var sum float32
			for i := range v[0] {
				sum += v[0][i] * v[1][i]
			}
			return float64(sum)
		})
		check(fmt.Sprintf("DdotUnitary n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			return DdotUnitary(v[0], v[1])
		}, func(v [][]float32) float64 {
			var sum float32
			for i := range v[0] {
				sum += v[0][i] * v[1][i]
			}
			return float64(sum)
		})
		check(fmt.Sprintf("ScalUnitary n=%d", n), []int{n}, func(v [][]float32) float64 {
			ScalUnitary(alpha, v[0])
			return 0
		}, func(v [][]float32) float64 {
			for i := range v[0] {
				v[0][i] *= alpha
			}
			return 0
		})
		check(fmt.Sprintf("ScalUnitaryTo n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			ScalUnitaryTo(v[1], alpha, v[0])
			return 0
		}, func(v [][]float32) float64 {
			for i, x := range v[0] {
				v[1][i] = alpha * x
			}
			return 0
		})
		check(fmt.Sprintf("SwapUnitary n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			SwapUnitary(v[0], v[1])
			return 0
		}, func(v [][]float32) float64 {
			for i, x := range v[0] {
				v[0][i], v[1][i] = v[1][i], x
			}
			return 0
		})
		check(fmt.Sprintf("RotUnitary n=%d", n), []int{n, n}, func(v [][]float32) float64 {
			RotUnitary(v[0], v[1], 2, 1)
			return 0
		}, func(v [][]float32) float64 {
			for i, x := range v[0] {
				v[0][i], v[1][i] = 2*x+v[1][i], 2*v[1][i]-x
			}
			return 0
		})
		check(fmt.Sprintf("Sum n=%d", n), []int{n}, func(v [][]float32) float64 {
			return float64(Sum(v[0]))
		}, func(v [][]float32) float64 {
			var sum float32
			for _, x := range v[0] {
				sum += x
			}
			return float64(sum)
		})
		for _, incX := range incs {
			lx, ix := span(n, incX)
			ux := uintptr(incX)
			if incX > 0 {
				check(fmt.Sprintf("ScalInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]float32) float64 {
					ScalInc(alpha, v[0], un, ux)
					return 0
				}, func(v [][]float32) float64 {
					for i := range n {
						v[0][i*incX] *= alpha
					}
					return 0
				})
				check(fmt.Sprintf("ScalIncTo n=%d incX=%d", n, incX), []int{lx, 2 * n}, func(v [][]float32) float64 {
					ScalIncTo(v[1], 2, alpha, v[0], un, ux)
					return 0
				}, func(v [][]float32) float64 {
					for i := range n {
						v[1][2*i] = alpha * v[0][i*incX]
					}
					return 0
				})
			}
			for _, incY := range incs {
				ly, iy := span(n, incY)
				uy := uintptr(incY)
				check(fmt.Sprintf("AxpyInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]float32) float64 {
					AxpyInc(alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]float32) float64 {
					for i := range n {
						v[1][int(iy)+i*incY] += alpha * v[0][int(ix)+i*incX]
					}
					return 0
				})
				check(fmt.Sprintf("AxpyIncTo n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly, 2 * n}, func(v [][]float32) float64 {
					AxpyIncTo(v[2], 2, 0, alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]float32) float64 {
					for i := range n {
						v[2][2*i] = alpha*v[0][int(ix)+i*incX] + v[1][int(iy)+i*incY]
					}
					return 0
				})
				check(fmt.Sprintf("DotInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]float32) float64 {
					return float64(DotInc(v[0], v[1], un, ux, uy, ix, iy))
				}, func(v [][]float32) float64 {
					var sum float32
					for i := range n {
						sum += v[0][int(ix)+i*incX] * v[1][int(iy)+i*incY]
					}
					return float64(sum)
				})
				check(fmt.Sprintf("DdotInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]float32) float64 {
					return DdotInc(v[0], v[1], un, ux, uy, ix, iy)
				}, func(v [][]float32) float64 {
					var sum float32
					for i := range n {
						sum += v[0][int(ix)+i*incX] * v[1][int(iy)+i*incY]
					}
					return float64(sum)
				})
			}
		}
	}
	for m := range 19 {
		for n := range 19 {
			um, un := uintptr(m), uintptr(n)
			lda := n + 2
			la := 0
			if m > 0 && n > 0 {
				la = (m-1)*lda + n
			} else {
				continue
			}
			for _, incX := range incs {
				for _, incY := range incs {
					ux, uy := uintptr(incX), uintptr(incY)
					xm, ixm := span(m, incX)
					yn, iyn := span(n, incY)
					name := fmt.Sprintf("m=%d n=%d incX=%d incY=%d", m, n, incX, incY)
					check("Ger "+name, []int{la, xm, yn}, func(v [][]float32) float64 {
						Ger(um, un, alpha, v[1], ux, v[2], uy, v[0], uintptr(lda))
						return 0
					}, func(v [][]float32) float64 {
						for i := range m {
							for j := range n {
								v[0][i*lda+j] += alpha * v[1][int(ixm)+i*incX] * v[2][int(iyn)+j*incY]
							}
						}
						return 0
					})
				}
			}
		}
	}
}
