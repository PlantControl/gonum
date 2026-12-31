// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build linux && go1.28 && goexperiment.simdstable && amd64 && !safe && !noasm && !gccgo

package f64

import (
	"fmt"
	"math"
	"math/rand/v2"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n elements that end or start at an inaccessible page.
func guarded(t *testing.T, n int, atEnd bool) []float64 {
	page := syscall.Getpagesize()
	size := n * 8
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
	return unsafe.Slice((*float64)(unsafe.Pointer(&mem[start:][:size+1][0])), n)
}

// TestKernelsGuarded compares each kernel, with and without AVX2, with plain
// loops on operands next to inaccessible pages.
func TestKernelsGuarded(t *testing.T) {
	avx := useAVX
	defer func() { useAVX = avx }()

	rnd := rand.New(rand.NewPCG(1, 1))
	const maxLen = 512
	var atStart, atEnd [3][]float64
	for i := range atStart {
		atStart[i] = guarded(t, maxLen, false)
		atEnd[i] = guarded(t, maxLen, true)
	}
	// Small powers of two make every operation exact, whatever the order, except
	// for the square roots.
	check := func(name string, lens []int, call, want func(v [][]float64) float64) {
		t.Helper()
		in := make([][]float64, len(lens))
		ref := make([][]float64, len(lens))
		for i, n := range lens {
			in[i] = make([]float64, n)
			for j := range in[i] {
				in[i][j] = float64(int(1)<<rnd.IntN(3)) * float64(1-2*rnd.IntN(2))
			}
			ref[i] = append([]float64(nil), in[i]...)
		}
		wantRet := want(ref)
		for _, use := range []bool{false, avx} {
			useAVX = use
			for _, end := range []bool{false, true} {
				v := make([][]float64, len(lens))
				for i, n := range lens {
					if end {
						v[i] = atEnd[i][maxLen-n:]
					} else {
						v[i] = atStart[i][:n]
					}
					copy(v[i], in[i])
				}
				if got := call(v); got != wantRet && !(math.Abs(got-wantRet) <= 1e-14*wantRet) {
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
		check(fmt.Sprintf("AxpyUnitary n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			AxpyUnitary(alpha, v[0], v[1])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[1][i] += alpha * x
			}
			return 0
		})
		check(fmt.Sprintf("AxpyUnitaryTo n=%d", n), []int{n, n, n}, func(v [][]float64) float64 {
			AxpyUnitaryTo(v[2], alpha, v[0], v[1])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[2][i] = alpha*x + v[1][i]
			}
			return 0
		})
		check(fmt.Sprintf("DotUnitary n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			return DotUnitary(v[0], v[1])
		}, func(v [][]float64) float64 {
			var sum float64
			for i := range v[0] {
				sum += v[0][i] * v[1][i]
			}
			return sum
		})
		check(fmt.Sprintf("ScalUnitary n=%d", n), []int{n}, func(v [][]float64) float64 {
			ScalUnitary(alpha, v[0])
			return 0
		}, func(v [][]float64) float64 {
			for i := range v[0] {
				v[0][i] *= alpha
			}
			return 0
		})
		check(fmt.Sprintf("ScalUnitaryTo n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			ScalUnitaryTo(v[1], alpha, v[0])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[1][i] = alpha * x
			}
			return 0
		})
		check(fmt.Sprintf("SwapUnitary n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			SwapUnitary(v[0], v[1])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[0][i], v[1][i] = v[1][i], x
			}
			return 0
		})
		check(fmt.Sprintf("RotUnitary n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			RotUnitary(v[0], v[1], 2, 1)
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[0][i], v[1][i] = 2*x+v[1][i], 2*v[1][i]-x
			}
			return 0
		})
		check(fmt.Sprintf("Sum n=%d", n), []int{n}, func(v [][]float64) float64 {
			return Sum(v[0])
		}, func(v [][]float64) float64 {
			var sum float64
			for _, x := range v[0] {
				sum += x
			}
			return sum
		})
		check(fmt.Sprintf("Add n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			Add(v[1], v[0])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[1][i] += x
			}
			return 0
		})
		check(fmt.Sprintf("AddConst n=%d", n), []int{n}, func(v [][]float64) float64 {
			AddConst(3, v[0])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[0][i] = x + 3
			}
			return 0
		})
		check(fmt.Sprintf("Div n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			Div(v[1], v[0])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[1][i] /= x
			}
			return 0
		})
		check(fmt.Sprintf("DivTo n=%d", n), []int{n, n, n}, func(v [][]float64) float64 {
			DivTo(v[2], v[0], v[1])
			return 0
		}, func(v [][]float64) float64 {
			for i, x := range v[0] {
				v[2][i] = x / v[1][i]
			}
			return 0
		})
		check(fmt.Sprintf("CumSum n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			CumSum(v[1], v[0])
			return 0
		}, func(v [][]float64) float64 {
			var sum float64
			for i, x := range v[0] {
				sum += x
				v[1][i] = sum
			}
			return 0
		})
		check(fmt.Sprintf("CumProd n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			CumProd(v[1], v[0])
			return 0
		}, func(v [][]float64) float64 {
			prod := 1.0
			for i, x := range v[0] {
				prod *= x
				v[1][i] = prod
			}
			return 0
		})
		check(fmt.Sprintf("L1Norm n=%d", n), []int{n}, func(v [][]float64) float64 {
			return L1Norm(v[0])
		}, func(v [][]float64) float64 {
			var sum float64
			for _, x := range v[0] {
				sum += math.Abs(x)
			}
			return sum
		})
		check(fmt.Sprintf("L1Dist n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			return L1Dist(v[0], v[1])
		}, func(v [][]float64) float64 {
			var sum float64
			for i, x := range v[0] {
				sum += math.Abs(x - v[1][i])
			}
			return sum
		})
		check(fmt.Sprintf("LinfDist n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			return LinfDist(v[0], v[1])
		}, func(v [][]float64) float64 {
			var sum float64
			for i, x := range v[0] {
				sum = max(sum, math.Abs(x-v[1][i]))
			}
			return sum
		})
		check(fmt.Sprintf("L2NormUnitary n=%d", n), []int{n}, func(v [][]float64) float64 {
			return L2NormUnitary(v[0])
		}, func(v [][]float64) float64 {
			var sum float64
			for _, x := range v[0] {
				sum += x * x
			}
			return math.Sqrt(sum)
		})
		check(fmt.Sprintf("L2DistanceUnitary n=%d", n), []int{n, n}, func(v [][]float64) float64 {
			return L2DistanceUnitary(v[0], v[1])
		}, func(v [][]float64) float64 {
			var sum float64
			for i, x := range v[0] {
				sum += (x - v[1][i]) * (x - v[1][i])
			}
			return math.Sqrt(sum)
		})
		for _, incX := range incs {
			lx, ix := span(n, incX)
			ux := uintptr(incX)
			if incX > 0 {
				check(fmt.Sprintf("ScalInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]float64) float64 {
					ScalInc(alpha, v[0], un, ux)
					return 0
				}, func(v [][]float64) float64 {
					for i := range n {
						v[0][i*incX] *= alpha
					}
					return 0
				})
				check(fmt.Sprintf("ScalIncTo n=%d incX=%d", n, incX), []int{lx, 2 * n}, func(v [][]float64) float64 {
					ScalIncTo(v[1], 2, alpha, v[0], un, ux)
					return 0
				}, func(v [][]float64) float64 {
					for i := range n {
						v[1][2*i] = alpha * v[0][i*incX]
					}
					return 0
				})
				check(fmt.Sprintf("L1NormInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]float64) float64 {
					return L1NormInc(v[0], n, incX)
				}, func(v [][]float64) float64 {
					var sum float64
					for i := range n {
						sum += math.Abs(v[0][i*incX])
					}
					return sum
				})
				check(fmt.Sprintf("L2NormInc n=%d incX=%d", n, incX), []int{lx}, func(v [][]float64) float64 {
					return L2NormInc(v[0], un, ux)
				}, func(v [][]float64) float64 {
					var sum float64
					for i := range n {
						sum += v[0][i*incX] * v[0][i*incX]
					}
					return math.Sqrt(sum)
				})
			}
			for _, incY := range incs {
				ly, iy := span(n, incY)
				uy := uintptr(incY)
				check(fmt.Sprintf("AxpyInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]float64) float64 {
					AxpyInc(alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]float64) float64 {
					for i := range n {
						v[1][int(iy)+i*incY] += alpha * v[0][int(ix)+i*incX]
					}
					return 0
				})
				check(fmt.Sprintf("AxpyIncTo n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly, 2 * n}, func(v [][]float64) float64 {
					AxpyIncTo(v[2], 2, 0, alpha, v[0], v[1], un, ux, uy, ix, iy)
					return 0
				}, func(v [][]float64) float64 {
					for i := range n {
						v[2][2*i] = alpha*v[0][int(ix)+i*incX] + v[1][int(iy)+i*incY]
					}
					return 0
				})
				check(fmt.Sprintf("DotInc n=%d incX=%d incY=%d", n, incX, incY), []int{lx, ly}, func(v [][]float64) float64 {
					return DotInc(v[0], v[1], un, ux, uy, ix, iy)
				}, func(v [][]float64) float64 {
					var sum float64
					for i := range n {
						sum += v[0][int(ix)+i*incX] * v[1][int(iy)+i*incY]
					}
					return sum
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
					check("Ger "+name, []int{la, xm, yn}, func(v [][]float64) float64 {
						Ger(um, un, alpha, v[1], ux, v[2], uy, v[0], uintptr(lda))
						return 0
					}, func(v [][]float64) float64 {
						for i := range m {
							for j := range n {
								v[0][i*lda+j] += alpha * v[1][int(ixm)+i*incX] * v[2][int(iyn)+j*incY]
							}
						}
						return 0
					})
					xn, ixn := span(n, incX)
					ym, iym := span(m, incY)
					for _, beta := range []float64{0, 1, 2} {
						name := fmt.Sprintf("%s beta=%v", name, beta)
						check("GemvN "+name, []int{la, xn, ym}, func(v [][]float64) float64 {
							GemvN(um, un, alpha, v[0], uintptr(lda), v[1], ux, beta, v[2], uy)
							return 0
						}, func(v [][]float64) float64 {
							for i := range m {
								var sum float64
								for j := range n {
									sum += v[0][i*lda+j] * v[1][int(ixn)+j*incX]
								}
								v[2][int(iym)+i*incY] = beta*v[2][int(iym)+i*incY] + alpha*sum
							}
							return 0
						})
						check("GemvT "+name, []int{la, xm, yn}, func(v [][]float64) float64 {
							GemvT(um, un, alpha, v[0], uintptr(lda), v[1], ux, beta, v[2], uy)
							return 0
						}, func(v [][]float64) float64 {
							for j := range n {
								var sum float64
								for i := range m {
									sum += v[0][i*lda+j] * v[1][int(ixm)+i*incX]
								}
								v[2][int(iyn)+j*incY] = beta*v[2][int(iyn)+j*incY] + alpha*sum
							}
							return 0
						})
					}
				}
			}
		}
	}
}
