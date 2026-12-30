// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build go1.28 && goexperiment.simdstable && (!amd64 || goexperiment.simd) && !safe && !noasm && !gccgo

package f64

import (
	"math"
	"math/bits"
	"simd"
	"unsafe"
)

func AddSIMD(dst, src []float64) {
	if !simdSlicesCompatible(dst[:len(src)], src) {
		for i, value := range src {
			dst[i] += value
		}
		return
	}
	width := simd.BroadcastFloat64s(0).Len()
	var i int
	for ; i+width <= len(src); i += width {
		simd.LoadFloat64s(dst[i : i+width]).Add(simd.LoadFloat64s(src[i : i+width])).Store(dst[i : i+width])
	}
	for ; i < len(src); i++ {
		dst[i] += src[i]
	}
}

func AddConstSIMD(alpha float64, x []float64) {
	a := simd.BroadcastFloat64s(alpha)
	width := a.Len()
	var i int
	for ; i+width <= len(x); i += width {
		simd.LoadFloat64s(x[i : i+width]).Add(a).Store(x[i : i+width])
	}
	for ; i < len(x); i++ {
		x[i] += alpha
	}
}

func axpyUnitaryPortableSIMD(alpha float64, x, y []float64) {
	if !simdSlicesCompatible(x, y[:len(x)]) {
		for i, value := range x {
			y[i] += alpha * value
		}
		return
	}
	a := simd.BroadcastFloat64s(alpha)
	width := a.Len()
	y = y[:len(x):len(x)]
	for len(x) >= 4*width {
		xb, yb := x[:4*width], y[:4*width]
		simd.LoadFloat64s(xb[0 : 1*width]).Mul(a).Add(simd.LoadFloat64s(yb[0 : 1*width])).Store(yb[0 : 1*width])
		simd.LoadFloat64s(xb[1*width : 2*width]).Mul(a).Add(simd.LoadFloat64s(yb[1*width : 2*width])).Store(yb[1*width : 2*width])
		simd.LoadFloat64s(xb[2*width : 3*width]).Mul(a).Add(simd.LoadFloat64s(yb[2*width : 3*width])).Store(yb[2*width : 3*width])
		simd.LoadFloat64s(xb[3*width : 4*width]).Mul(a).Add(simd.LoadFloat64s(yb[3*width : 4*width])).Store(yb[3*width : 4*width])
		x, y = x[4*width:], y[4*width:]
	}
	for len(x) >= width {
		simd.LoadFloat64s(x[:width]).Mul(a).Add(simd.LoadFloat64s(y[:width])).Store(y[:width])
		x, y = x[width:], y[width:]
	}
	for i, value := range x {
		y[i] += alpha * value
	}
}

func axpyUnitaryToPortableSIMD(dst []float64, alpha float64, x, y []float64) {
	if !simdSlicesCompatible(dst[:len(x)], x) || !simdSlicesCompatible(dst[:len(x)], y[:len(x)]) {
		for i, value := range x {
			dst[i] = alpha*value + y[i]
		}
		return
	}
	a := simd.BroadcastFloat64s(alpha)
	width := a.Len()
	y, dst = y[:len(x):len(x)], dst[:len(x):len(x)]
	for len(x) >= 4*width {
		xb, yb := x[:4*width], y[:4*width]
		db := dst[:4*width]
		simd.LoadFloat64s(xb[0 : 1*width]).Mul(a).Add(simd.LoadFloat64s(yb[0 : 1*width])).Store(db[0 : 1*width])
		simd.LoadFloat64s(xb[1*width : 2*width]).Mul(a).Add(simd.LoadFloat64s(yb[1*width : 2*width])).Store(db[1*width : 2*width])
		simd.LoadFloat64s(xb[2*width : 3*width]).Mul(a).Add(simd.LoadFloat64s(yb[2*width : 3*width])).Store(db[2*width : 3*width])
		simd.LoadFloat64s(xb[3*width : 4*width]).Mul(a).Add(simd.LoadFloat64s(yb[3*width : 4*width])).Store(db[3*width : 4*width])
		x, y = x[4*width:], y[4*width:]
		dst = dst[4*width:]
	}
	for len(x) >= width {
		simd.LoadFloat64s(x[:width]).Mul(a).Add(simd.LoadFloat64s(y[:width])).Store(dst[:width])
		x, y, dst = x[width:], y[width:], dst[width:]
	}
	for i, value := range x {
		dst[i] = alpha*value + y[i]
	}
}

func axpyIncPortableSIMD(alpha float64, x, y []float64, n, incX, incY, ix, iy uintptr) {
	if n == 0 {
		return
	}
	if incX == 1 && incY == 1 {
		AxpyUnitarySIMD(alpha, x[ix:ix+n], y[iy:iy+n])
		return
	}
	if incX == 0 || incY == 0 || !simdSlicesCompatible(x, y) || unsafe.SliceData(x) == unsafe.SliceData(y) {
		for ; n > 0; n-- {
			y[iy] += alpha * x[ix]
			ix += incX
			iy += incY
		}
		return
	}

	if !scalarStridesSIMD {
		a := simd.BroadcastFloat64s(alpha)
		width := a.Len()
		// Integer staging avoids legacy SSE loads between AVX operations on amd64.
		xb := make([]uint64, width)
		yb := make([]uint64, width)
		remaining := int(n)
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				xb[lane] = *(*uint64)(unsafe.Pointer(&x[ix]))
				yb[lane] = *(*uint64)(unsafe.Pointer(&y[iy]))
				ix += incX
				iy += incY
			}
			simd.LoadUint64s(xb).BitsToFloat64().Mul(a).Add(simd.LoadUint64s(yb).BitsToFloat64()).ToBits().Store(yb)
			write := iy - uintptr(width)*incY
			for lane := 0; lane < width; lane++ {
				*(*uint64)(unsafe.Pointer(&y[write])) = yb[lane]
				write += incY
			}
			remaining -= width
		}
		for ; remaining > 0; remaining-- {
			y[iy] += alpha * x[ix]
			ix += incX
			iy += incY
		}
		return
	}

	if simdPositiveSpan(len(x), n, incX, ix) && simdPositiveSpan(len(y), n, incY, iy) {
		axpyIncPositiveSIMD(alpha, unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy]), n, incX*8, incY*8)
		return
	}

	// Direct scalar operations avoid packing and scattering sparse lanes.
	// The separate path above preserves dependencies when inputs overlap.
	for ; n >= 4; n -= 4 {
		y[iy] += alpha * x[ix]
		y[iy+incY] += alpha * x[ix+incX]
		y[iy+2*incY] += alpha * x[ix+2*incX]
		y[iy+3*incY] += alpha * x[ix+3*incX]
		ix += 4 * incX
		iy += 4 * incY
	}
	for ; n > 0; n-- {
		y[iy] += alpha * x[ix]
		ix += incX
		iy += incY
	}
}

func axpyIncToPortableSIMD(dst []float64, incDst, idst uintptr, alpha float64, x, y []float64, n, incX, incY, ix, iy uintptr) {
	if n == 0 {
		return
	}
	if incDst == 1 && incX == 1 && incY == 1 {
		AxpyUnitaryToSIMD(dst[idst:idst+n], alpha, x[ix:ix+n], y[iy:iy+n])
		return
	}
	if incDst == 0 || incX == 0 || incY == 0 || !simdSlicesCompatible(dst, x) || !simdSlicesCompatible(dst, y) || unsafe.SliceData(dst) == unsafe.SliceData(x) || unsafe.SliceData(dst) == unsafe.SliceData(y) {
		for ; n > 0; n-- {
			dst[idst] = alpha*x[ix] + y[iy]
			idst += incDst
			ix += incX
			iy += incY
		}
		return
	}

	if !scalarStridesSIMD {
		a := simd.BroadcastFloat64s(alpha)
		width := a.Len()
		xb := make([]uint64, width)
		yb := make([]uint64, width)
		out := make([]uint64, width)
		remaining := int(n)
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				xb[lane] = *(*uint64)(unsafe.Pointer(&x[ix]))
				yb[lane] = *(*uint64)(unsafe.Pointer(&y[iy]))
				ix += incX
				iy += incY
			}
			simd.LoadUint64s(xb).BitsToFloat64().Mul(a).Add(simd.LoadUint64s(yb).BitsToFloat64()).ToBits().Store(out)
			for lane := 0; lane < width; lane++ {
				*(*uint64)(unsafe.Pointer(&dst[idst])) = out[lane]
				idst += incDst
			}
			remaining -= width
		}
		for ; remaining > 0; remaining-- {
			dst[idst] = alpha*x[ix] + y[iy]
			ix += incX
			iy += incY
			idst += incDst
		}
		return
	}

	if simdPositiveSpan(len(x), n, incX, ix) && simdPositiveSpan(len(y), n, incY, iy) && simdPositiveSpan(len(dst), n, incDst, idst) {
		axpyIncToPositiveSIMD(alpha, unsafe.Pointer(&x[ix]), unsafe.Pointer(&y[iy]), unsafe.Pointer(&dst[idst]), n, incX*8, incY*8, incDst*8)
		return
	}

	for ; n >= 4; n -= 4 {
		dst[idst] = alpha*x[ix] + y[iy]
		dst[idst+incDst] = alpha*x[ix+incX] + y[iy+incY]
		dst[idst+2*incDst] = alpha*x[ix+2*incX] + y[iy+2*incY]
		dst[idst+3*incDst] = alpha*x[ix+3*incX] + y[iy+3*incY]
		ix += 4 * incX
		iy += 4 * incY
		idst += 4 * incDst
	}
	for ; n > 0; n-- {
		dst[idst] = alpha*x[ix] + y[iy]
		ix += incX
		iy += incY
		idst += incDst
	}
}

func CumSumSIMD(dst, src []float64) []float64 {
	if !simdSlicesCompatible(dst[:len(src)], src) {
		var sum float64
		for i, value := range src {
			sum += value
			dst[i] = sum
		}
		return dst
	}
	if scalarPrefixesSIMD && simd.BroadcastFloat64s(0).Len() >= 4 {
		return cumSumBlocksSIMD(dst, src)
	}

	width := simd.BroadcastFloat64s(0).Len()
	lanes := make([]float64, width)
	var sum float64
	var i int
	for ; i+width <= len(src); i += width {
		simd.LoadFloat64s(src[i : i+width]).Store(lanes[:])
		// Peel the first step so two-lane vectors have no inner loop.
		if width > 1 {
			lanes[1] += lanes[0]
		}
		for lane := 2; lane < width; lane++ {
			lanes[lane] += lanes[lane-1]
		}
		result := simd.LoadFloat64s(lanes).Add(simd.BroadcastFloat64s(sum))
		sum = lanes[width-1] + sum
		result.Store(dst[i : i+width])
	}
	for ; i < len(src); i++ {
		sum += src[i]
		dst[i] = sum
	}
	return dst
}

func CumProdSIMD(dst, src []float64) []float64 {
	if !simdSlicesCompatible(dst[:len(src)], src) {
		product := 1.0
		for i, value := range src {
			product *= value
			dst[i] = product
		}
		return dst
	}
	if scalarPrefixesSIMD && simd.BroadcastFloat64s(0).Len() >= 4 {
		return cumProdBlocksSIMD(dst, src)
	}

	width := simd.BroadcastFloat64s(0).Len()
	lanes := make([]float64, width)
	product := 1.0
	var i int
	for ; i+width <= len(src); i += width {
		simd.LoadFloat64s(src[i : i+width]).Store(lanes[:])
		if width > 1 {
			lanes[1] *= lanes[0]
		}
		for lane := 2; lane < width; lane++ {
			lanes[lane] *= lanes[lane-1]
		}
		result := simd.LoadFloat64s(lanes).Mul(simd.BroadcastFloat64s(product))
		product = lanes[width-1] * product
		result.Store(dst[i : i+width])
	}
	for ; i < len(src); i++ {
		product *= src[i]
		dst[i] = product
	}
	return dst
}

func divPortableSIMD(dst, src []float64) {
	if !simdSlicesCompatible(dst[:len(src)], src) {
		for i, value := range src {
			dst[i] /= value
		}
		return
	}
	width := simd.BroadcastFloat64s(0).Len()
	var i int
	for ; i+width <= len(src); i += width {
		simd.LoadFloat64s(dst[i : i+width]).Div(simd.LoadFloat64s(src[i : i+width])).Store(dst[i : i+width])
	}
	for ; i < len(src); i++ {
		dst[i] /= src[i]
	}
}

func divToPortableSIMD(dst, x, y []float64) []float64 {
	if !simdSlicesCompatible(dst[:len(x)], x) || !simdSlicesCompatible(dst[:len(x)], y[:len(x)]) {
		for i, value := range x {
			dst[i] = value / y[i]
		}
		return dst
	}
	width := simd.BroadcastFloat64s(0).Len()
	var i int
	for ; i+width <= len(x); i += width {
		simd.LoadFloat64s(x[i : i+width]).Div(simd.LoadFloat64s(y[i : i+width])).Store(dst[i : i+width])
	}
	for ; i < len(x); i++ {
		dst[i] = x[i] / y[i]
	}
	return dst
}

func dotUnitaryPortableEntrySIMD(x, y []float64) float64 {
	if scalarStridesSIMD && !simd.Emulated() && len(x) < 32 {
		result := dotShortHardwareSIMD(x, y)
		if math.Float64bits(result)&0x7ff0000000000000 != 0x7ff0000000000000 {
			return result
		}
	}
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	width := acc.Len()
	y = y[:len(x):len(x)]
	for len(x) >= 4*width {
		xblock, yblock := x[:4*width], y[:4*width]
		acc = simd.LoadFloat64s(xblock[:width]).Mul(simd.LoadFloat64s(yblock[:width])).Add(acc)
		acc1 = simd.LoadFloat64s(xblock[width : 2*width]).Mul(simd.LoadFloat64s(yblock[width : 2*width])).Add(acc1)
		acc2 = simd.LoadFloat64s(xblock[2*width : 3*width]).Mul(simd.LoadFloat64s(yblock[2*width : 3*width])).Add(acc2)
		acc3 = simd.LoadFloat64s(xblock[3*width : 4*width]).Mul(simd.LoadFloat64s(yblock[3*width : 4*width])).Add(acc3)
		x, y = x[4*width:], y[4*width:]
	}
	acc = acc.Add(acc1).Add(acc2.Add(acc3))
	for len(x) >= width {
		acc = simd.LoadFloat64s(x[:width]).Mul(simd.LoadFloat64s(y[:width])).Add(acc)
		x, y = x[width:], y[width:]
	}
	sum := reduceF64(acc)
	for i, value := range x {
		sum += value * y[i]
	}
	return sum
}

func dotUnitaryOriginalSIMD(x, y []float64) float64 {
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	width := acc.Len()
	y = y[:len(x):len(x)]
	for len(x) >= 4*width {
		xblock, yblock := x[:4*width], y[:4*width]
		acc = simd.LoadFloat64s(xblock[:width]).Mul(simd.LoadFloat64s(yblock[:width])).Add(acc)
		acc1 = simd.LoadFloat64s(xblock[width : 2*width]).Mul(simd.LoadFloat64s(yblock[width : 2*width])).Add(acc1)
		acc2 = simd.LoadFloat64s(xblock[2*width : 3*width]).Mul(simd.LoadFloat64s(yblock[2*width : 3*width])).Add(acc2)
		acc3 = simd.LoadFloat64s(xblock[3*width : 4*width]).Mul(simd.LoadFloat64s(yblock[3*width : 4*width])).Add(acc3)
		x, y = x[4*width:], y[4*width:]
	}
	acc = acc.Add(acc1).Add(acc2.Add(acc3))
	for len(x) >= width {
		acc = simd.LoadFloat64s(x[:width]).Mul(simd.LoadFloat64s(y[:width])).Add(acc)
		x, y = x[width:], y[width:]
	}
	sum := reduceF64(acc)
	for i, value := range x {
		sum += value * y[i]
	}
	return sum
}

func DotIncSIMD(x, y []float64, n, incX, incY, ix, iy uintptr) float64 {
	if n == 0 {
		return 0
	}
	if incX == 1 && incY == 1 {
		return DotUnitarySIMD(x[ix:ix+n], y[iy:iy+n])
	}
	if !scalarStridesSIMD {
		acc := simd.BroadcastFloat64s(0)
		width := acc.Len()
		xb := make([]uint64, width)
		yb := make([]uint64, width)
		remaining := int(n)
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				xb[lane] = *(*uint64)(unsafe.Pointer(&x[ix]))
				yb[lane] = *(*uint64)(unsafe.Pointer(&y[iy]))
				ix += incX
				iy += incY
			}
			acc = simd.LoadUint64s(xb).BitsToFloat64().Mul(simd.LoadUint64s(yb).BitsToFloat64()).Add(acc)
			remaining -= width
		}
		sum := reduceF64(acc)
		for ; remaining > 0; remaining-- {
			sum += x[ix] * y[iy]
			ix += incX
			iy += incY
		}
		return sum
	}
	nStart, ixStart, iyStart := n, ix, iy

	var sum, sum1, sum2, sum3 float64
	for ; n >= 4; n -= 4 {
		sum += x[ix] * y[iy]
		sum1 += x[ix+incX] * y[iy+incY]
		sum2 += x[ix+2*incX] * y[iy+2*incY]
		sum3 += x[ix+3*incX] * y[iy+3*incY]
		ix += 4 * incX
		iy += 4 * incY
	}
	sum = (sum + sum1) + (sum2 + sum3)
	for ; n > 0; n-- {
		sum += x[ix] * y[iy]
		ix += incX
		iy += incY
	}
	// A different accumulator grouping may overflow before cancellation.
	// Retry the established vector grouping for exceptional results.
	if math.IsInf(sum, 0) || math.IsNaN(sum) {
		return dotIncPortableSIMD(x, y, nStart, incX, incY, ixStart, iyStart)
	}
	return sum
}

func dotIncPortableSIMD(x, y []float64, n, incX, incY, ix, iy uintptr) float64 {
	acc := simd.BroadcastFloat64s(0)
	width := acc.Len()
	xb := make([]uint64, width)
	yb := make([]uint64, width)
	remaining := int(n)
	for remaining >= width {
		for lane := 0; lane < width; lane++ {
			xb[lane] = *(*uint64)(unsafe.Pointer(&x[ix]))
			yb[lane] = *(*uint64)(unsafe.Pointer(&y[iy]))
			ix += incX
			iy += incY
		}
		acc = simd.LoadUint64s(xb).BitsToFloat64().Mul(simd.LoadUint64s(yb).BitsToFloat64()).Add(acc)
		remaining -= width
	}
	sum := reduceF64(acc)
	for ; remaining > 0; remaining-- {
		sum += x[ix] * y[iy]
		ix += incX
		iy += incY
	}
	return sum
}

func l1NormPortableSIMD(x []float64) float64 {
	acc := simd.BroadcastFloat64s(0)
	width := acc.Len()
	var i int
	for ; i+width <= len(x); i += width {
		acc = simd.LoadFloat64s(x[i : i+width]).Abs().Add(acc)
	}
	sum := reduceF64(acc)
	for ; i < len(x); i++ {
		sum += math.Abs(x[i])
	}
	return sum
}

func L1NormIncSIMD(x []float64, n, incX int) float64 {
	if n <= 0 {
		return 0
	}
	// Match L1NormInc: zero stride is an empty loop and reads no input.
	if incX == 0 {
		return 0
	}
	if incX == 1 {
		return L1NormSIMD(x[:n])
	}
	if !scalarStridesSIMD {
		acc := simd.BroadcastFloat64s(0)
		width := acc.Len()
		values := make([]uint64, width)
		index := 0
		remaining := n
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				values[lane] = *(*uint64)(unsafe.Pointer(&x[index]))
				index += incX
			}
			acc = simd.LoadUint64s(values).BitsToFloat64().Abs().Add(acc)
			remaining -= width
		}
		sum := reduceF64(acc)
		for ; remaining > 0; remaining-- {
			sum += math.Abs(x[index])
			index += incX
		}
		return sum
	}

	// Near overflow, rounding in the hardware grouping may turn an established
	// finite result into infinity. Preserve the original grouping as a retry.
	if sum, ok := l1NormIncHardwareSIMD(x, n, incX); ok && math.Float64bits(sum)&0x7ff0000000000000 != 0x7ff0000000000000 {
		return sum
	}

	if simdPositiveSpan(len(x), uintptr(n), uintptr(incX), 0) {
		base := unsafe.Pointer(unsafe.SliceData(x))
		step, offset := uintptr(incX)*8, uintptr(0)
		var sum, sum1, sum2, sum3 float64
		for ; n >= 4; n -= 4 {
			sum += math.Abs(*simdStrideAt(base, offset))
			sum1 += math.Abs(*simdStrideAt(base, offset+step))
			sum2 += math.Abs(*simdStrideAt(base, offset+2*step))
			sum3 += math.Abs(*simdStrideAt(base, offset+3*step))
			offset += 4 * step
		}
		sum = (sum + sum1) + (sum2 + sum3)
		for ; n > 0; n-- {
			sum += math.Abs(*simdStrideAt(base, offset))
			offset += step
		}
		return sum
	}

	var sum, sum1, sum2, sum3 float64
	index := 0
	for ; n >= 4; n -= 4 {
		sum += math.Abs(x[index])
		sum1 += math.Abs(x[index+incX])
		sum2 += math.Abs(x[index+2*incX])
		sum3 += math.Abs(x[index+3*incX])
		index += 4 * incX
	}
	sum = (sum + sum1) + (sum2 + sum3)
	for ; n > 0; n-- {
		sum += math.Abs(x[index])
		index += incX
	}
	return sum
}

func l1DistPortableSIMD(x, y []float64) float64 {
	acc := simd.BroadcastFloat64s(0)
	width := acc.Len()
	var i int
	for ; i+width <= len(x); i += width {
		acc = simd.LoadFloat64s(x[i : i+width]).Sub(simd.LoadFloat64s(y[i : i+width])).Abs().Add(acc)
	}
	sum := reduceF64(acc)
	for ; i < len(x); i++ {
		sum += math.Abs(x[i] - y[i])
	}
	return sum
}

func LinfDistSIMD(x, y []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	if shortElementwiseHardwareSIMD(len(x)) {
		if result, ok := linfShortHardwareSIMD(x, y); ok {
			return result
		}
	}
	return linfDistOriginalSIMD(x, y)
}

func linfDistOriginalSIMD(x, y []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	y = y[:len(x):len(x)]
	acc := simd.BroadcastFloat64s(math.NaN())
	width := acc.Len()
	var i int
	for ; i+width <= len(x); i += width {
		v := simd.LoadFloat64s(y[i : i+width]).Sub(simd.LoadFloat64s(x[i : i+width])).Abs()
		// Like the scalar recurrence, ignore NaNs unless all values are NaN.
		acc = v.IfElse(v.Greater(acc).Or(acc.NotEqual(acc)), acc)
	}
	lanes := make([]float64, width)
	acc.Store(lanes)
	maximum := math.NaN()
	for _, v := range lanes {
		if v > maximum || math.IsNaN(maximum) {
			maximum = v
		}
	}
	for ; i < len(x); i++ {
		v := math.Abs(y[i] - x[i])
		if v > maximum || math.IsNaN(maximum) {
			maximum = v
		}
	}
	return maximum
}

// Ordinary magnitudes admit a direct sum of squares. If that sum overflows,
// is non-finite, or is too small to bound accumulated underflow error, retry
// with the scaled recurrence. The lower bound leaves at least 2^104 between
// the sum and one rounded-away subnormal per element.
func normSumUsable(sum float64, n int) bool {
	return sum >= float64(n)*0x1p-970 && sum < math.Inf(1)
}

func l2NormUnitaryPortableSIMD(x []float64) float64 {
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	corr, corr1, corr2, corr3 := acc, acc, acc, acc
	width := acc.Len()
	i := 0
	for ; i+4*width <= len(x); i += 4 * width {
		v0 := simd.LoadFloat64s(x[i : i+width])
		v1 := simd.LoadFloat64s(x[i+width : i+2*width])
		v2 := simd.LoadFloat64s(x[i+2*width : i+3*width])
		v3 := simd.LoadFloat64s(x[i+3*width : i+4*width])
		acc, corr = normSquareSIMD(v0, acc, corr)
		acc1, corr1 = normSquareSIMD(v1, acc1, corr1)
		acc2, corr2 = normSquareSIMD(v2, acc2, corr2)
		acc3, corr3 = normSquareSIMD(v3, acc3, corr3)
	}
	acc, corr = normMergeSIMD(acc, corr, acc1, corr1)
	acc, corr = normMergeSIMD(acc, corr, acc2, corr2)
	acc, corr = normMergeSIMD(acc, corr, acc3, corr3)
	for ; i+width <= len(x); i += width {
		v := simd.LoadFloat64s(x[i : i+width])
		acc, corr = normSquareSIMD(v, acc, corr)
	}
	sum, correction := normReduceSIMD(acc, corr)
	for ; i < len(x); i++ {
		sum, correction = normSquareScalar(x[i], sum, correction)
	}
	sum += correction
	if normSumUsable(sum, len(x)) {
		return math.Sqrt(sum)
	}
	return l2NormUnitaryScalar(x)
}

func L2NormIncSIMD(x []float64, n, incX uintptr) float64 {
	if n == 0 {
		return 0
	}
	if incX == 1 {
		return L2NormUnitarySIMD(x[:n])
	}
	if norm, ok := l2NormIncHardwareSIMD(x, n, incX); ok {
		return norm
	}
	acc := simd.BroadcastFloat64s(0)
	corr := acc
	width := acc.Len()
	lanes := make([]uint64, width)
	index := uintptr(0)
	remaining := int(n)
	for remaining >= width {
		for lane := range lanes {
			lanes[lane] = *(*uint64)(unsafe.Pointer(&x[index]))
			index += incX
		}
		v := simd.LoadUint64s(lanes).BitsToFloat64()
		acc, corr = normSquareSIMD(v, acc, corr)
		remaining -= width
	}
	sum, correction := normReduceSIMD(acc, corr)
	for ; remaining > 0; remaining-- {
		sum, correction = normSquareScalar(x[index], sum, correction)
		index += incX
	}
	sum += correction
	if normSumUsable(sum, int(n)) {
		return math.Sqrt(sum)
	}
	return l2NormIncScalar(x, n, incX)
}

func l2DistanceUnitaryPortableSIMD(x, y []float64) float64 {
	y = y[:len(x):len(x)]
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	corr, corr1, corr2, corr3 := acc, acc, acc, acc
	width := acc.Len()
	i := 0
	for ; i+4*width <= len(x); i += 4 * width {
		v0 := simd.LoadFloat64s(x[i : i+width]).Sub(simd.LoadFloat64s(y[i : i+width]))
		v1 := simd.LoadFloat64s(x[i+width : i+2*width]).Sub(simd.LoadFloat64s(y[i+width : i+2*width]))
		v2 := simd.LoadFloat64s(x[i+2*width : i+3*width]).Sub(simd.LoadFloat64s(y[i+2*width : i+3*width]))
		v3 := simd.LoadFloat64s(x[i+3*width : i+4*width]).Sub(simd.LoadFloat64s(y[i+3*width : i+4*width]))
		acc, corr = normSquareSIMD(v0, acc, corr)
		acc1, corr1 = normSquareSIMD(v1, acc1, corr1)
		acc2, corr2 = normSquareSIMD(v2, acc2, corr2)
		acc3, corr3 = normSquareSIMD(v3, acc3, corr3)
	}
	acc, corr = normMergeSIMD(acc, corr, acc1, corr1)
	acc, corr = normMergeSIMD(acc, corr, acc2, corr2)
	acc, corr = normMergeSIMD(acc, corr, acc3, corr3)
	for ; i+width <= len(x); i += width {
		v := simd.LoadFloat64s(x[i : i+width]).Sub(simd.LoadFloat64s(y[i : i+width]))
		acc, corr = normSquareSIMD(v, acc, corr)
	}
	sum, correction := normReduceSIMD(acc, corr)
	for ; i < len(x); i++ {
		sum, correction = normSquareScalar(x[i]-y[i], sum, correction)
	}
	sum += correction
	if normSumUsable(sum, len(x)) {
		return math.Sqrt(sum)
	}
	return l2DistanceUnitaryScalar(x, y)
}

// The sum-of-squares fast path compensates summation error. On fused MulAdd
// backends it also recovers product error, following TwoProductFMA and Dot2
// from Ogita, Rump and Oishi (2005):
// https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf
func normSquareSIMD(v, sum, correction simd.Float64s) (simd.Float64s, simd.Float64s) {
	product := v.Mul(v)
	productError := v.MulAdd(v, product.Neg())
	next, sumError := normTwoSumSIMD(sum, product)
	return next, correction.Add(sumError.Add(productError))
}

func normTwoSumSIMD(a, b simd.Float64s) (simd.Float64s, simd.Float64s) {
	sum := a.Add(b)
	bVirtual := sum.Sub(a)
	return sum, a.Sub(sum.Sub(bVirtual)).Add(b.Sub(bVirtual))
}

func normMergeSIMD(sum, correction, other, otherCorrection simd.Float64s) (simd.Float64s, simd.Float64s) {
	next, sumError := normTwoSumSIMD(sum, other)
	return next, correction.Add(otherCorrection.Add(sumError))
}

func normReduceSIMD(sumVector, correctionVector simd.Float64s) (sum, correction float64) {
	width := sumVector.Len()
	sums, corrections := make([]float64, width), make([]float64, width)
	sumVector.Store(sums)
	correctionVector.Store(corrections)
	for i, v := range sums {
		var sumError float64
		sum, sumError = normTwoSumScalar(sum, v)
		correction += sumError + corrections[i]
	}
	return sum, correction
}

func normSquareScalar(v, sum, correction float64) (float64, float64) {
	product := float64(v * v)
	productError := math.FMA(v, v, -product)
	next, sumError := normTwoSumScalar(sum, product)
	return next, correction + (sumError + productError)
}

func normTwoSumScalar(a, b float64) (float64, float64) {
	sum := a + b
	bVirtual := sum - a
	return sum, (a - (sum - bVirtual)) + (b - bVirtual)
}

func ScalUnitarySIMD(alpha float64, x []float64) {
	if shortScalHardwareSIMD(len(x)) {
		scalShortHardwareSIMD(x, alpha, x)
		return
	}
	scalUnitaryOriginalSIMD(alpha, x)
}

func scalUnitaryOriginalSIMD(alpha float64, x []float64) {
	a := simd.BroadcastFloat64s(alpha)
	width := a.Len()
	var i int
	for ; i+4*width <= len(x); i += 4 * width {
		xb := x[i : i+4*width]
		simd.LoadFloat64s(xb[0*width : (0+1)*width]).Mul(a).Store(xb[0*width : (0+1)*width])
		simd.LoadFloat64s(xb[1*width : (1+1)*width]).Mul(a).Store(xb[1*width : (1+1)*width])
		simd.LoadFloat64s(xb[2*width : (2+1)*width]).Mul(a).Store(xb[2*width : (2+1)*width])
		simd.LoadFloat64s(xb[3*width : (3+1)*width]).Mul(a).Store(xb[3*width : (3+1)*width])
	}
	for ; i+width <= len(x); i += width {
		simd.LoadFloat64s(x[i : i+width]).Mul(a).Store(x[i : i+width])
	}
	for ; i < len(x); i++ {
		x[i] *= alpha
	}
}

func ScalUnitaryToSIMD(dst []float64, alpha float64, x []float64) {
	if !simdSlicesCompatible(dst[:len(x)], x) {
		for i, value := range x {
			dst[i] = alpha * value
		}
		return
	}
	if scalToHardwareSIMD(len(x)) {
		scalShortHardwareSIMD(dst, alpha, x)
		return
	}
	scalUnitaryToOriginalSIMD(dst, alpha, x)
}

func scalUnitaryToOriginalSIMD(dst []float64, alpha float64, x []float64) {
	a := simd.BroadcastFloat64s(alpha)
	width := a.Len()
	var i int
	for ; i+4*width <= len(x); i += 4 * width {
		xb := x[i : i+4*width]
		dstb := dst[i : i+4*width]
		simd.LoadFloat64s(xb[0*width : (0+1)*width]).Mul(a).Store(dstb[0*width : (0+1)*width])
		simd.LoadFloat64s(xb[1*width : (1+1)*width]).Mul(a).Store(dstb[1*width : (1+1)*width])
		simd.LoadFloat64s(xb[2*width : (2+1)*width]).Mul(a).Store(dstb[2*width : (2+1)*width])
		simd.LoadFloat64s(xb[3*width : (3+1)*width]).Mul(a).Store(dstb[3*width : (3+1)*width])
	}
	for ; i+width <= len(x); i += width {
		simd.LoadFloat64s(x[i : i+width]).Mul(a).Store(dst[i : i+width])
	}
	for ; i < len(x); i++ {
		dst[i] = alpha * x[i]
	}
}

// simdPositiveSpan checks all addresses without overflowing the product. Invalid
// or descending spans retain the checked scalar loop, including its panic and
// partial-update behavior. The fast loops only form pointers they dereference.
func simdPositiveSpan(length int, n, inc, start uintptr) bool {
	if n < 4 || inc == 0 || start >= uintptr(length) {
		return false
	}
	hi, span := bits.Mul(uint(n-1), uint(inc))
	return hi == 0 && span < uint(uintptr(length)-start)
}

func simdStrideAt(base unsafe.Pointer, offset uintptr) *float64 {
	return (*float64)(unsafe.Add(base, offset))
}

func scalIncOriginalSIMD(alpha float64, x []float64, n, incX uintptr) {
	if n == 0 {
		return
	}
	if incX == 1 {
		ScalUnitarySIMD(alpha, x[:n])
		return
	}
	if incX == 0 {
		for ; n > 0; n-- {
			x[0] *= alpha
		}
		return
	}

	if !scalarStridesSIMD {
		width := simd.BroadcastFloat64s(0).Len()
		a := simd.BroadcastFloat64s(alpha)
		values := make([]uint64, width)
		var index uintptr
		remaining := int(n)
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				values[lane] = *(*uint64)(unsafe.Pointer(&x[index]))
				index += incX
			}
			simd.LoadUint64s(values).BitsToFloat64().Mul(a).ToBits().Store(values)
			write := index - uintptr(width)*incX
			for lane := 0; lane < width; lane++ {
				*(*uint64)(unsafe.Pointer(&x[write])) = values[lane]
				write += incX
			}
			remaining -= width
		}
		for ; remaining > 0; remaining-- {
			x[index] *= alpha
			index += incX
		}
		return
	}

	if simdPositiveSpan(len(x), n, incX, 0) {
		base := unsafe.Pointer(unsafe.SliceData(x))
		step, offset := incX*8, uintptr(0)
		for ; n >= 4; n -= 4 {
			v0, v1 := *simdStrideAt(base, offset), *simdStrideAt(base, offset+step)
			v2, v3 := *simdStrideAt(base, offset+2*step), *simdStrideAt(base, offset+3*step)
			*simdStrideAt(base, offset) = alpha * v0
			*simdStrideAt(base, offset+step) = alpha * v1
			*simdStrideAt(base, offset+2*step) = alpha * v2
			*simdStrideAt(base, offset+3*step) = alpha * v3
			offset += 4 * step
		}
		for ; n > 0; n-- {
			*simdStrideAt(base, offset) *= alpha
			offset += step
		}
		return
	}

	var index uintptr
	for ; n >= 4; n -= 4 {
		x[index] *= alpha
		x[index+incX] *= alpha
		x[index+2*incX] *= alpha
		x[index+3*incX] *= alpha
		index += 4 * incX
	}
	for ; n > 0; n-- {
		x[index] *= alpha
		index += incX
	}
}

func scalIncToOriginalSIMD(dst []float64, incDst uintptr, alpha float64, x []float64, n, incX uintptr) {
	if n == 0 {
		return
	}
	if incDst == 1 && incX == 1 {
		ScalUnitaryToSIMD(dst[:n], alpha, x[:n])
		return
	}
	if incX == 0 || incDst == 0 || !simdSlicesCompatible(dst, x) || unsafe.SliceData(dst) == unsafe.SliceData(x) {
		var ix, idst uintptr
		for ; n > 0; n-- {
			dst[idst] = alpha * x[ix]
			ix += incX
			idst += incDst
		}
		return
	}

	if !scalarStridesSIMD {
		width := simd.BroadcastFloat64s(0).Len()
		a := simd.BroadcastFloat64s(alpha)
		values := make([]uint64, width)
		var ix, idst uintptr
		remaining := int(n)
		for remaining >= width {
			for lane := 0; lane < width; lane++ {
				values[lane] = *(*uint64)(unsafe.Pointer(&x[ix]))
				ix += incX
			}
			simd.LoadUint64s(values).BitsToFloat64().Mul(a).ToBits().Store(values)
			for lane := 0; lane < width; lane++ {
				*(*uint64)(unsafe.Pointer(&dst[idst])) = values[lane]
				idst += incDst
			}
			remaining -= width
		}
		for ; remaining > 0; remaining-- {
			dst[idst] = alpha * x[ix]
			ix += incX
			idst += incDst
		}
		return
	}

	if simdPositiveSpan(len(x), n, incX, 0) && simdPositiveSpan(len(dst), n, incDst, 0) {
		xp, dp := unsafe.Pointer(unsafe.SliceData(x)), unsafe.Pointer(unsafe.SliceData(dst))
		sx, sd := incX*8, incDst*8
		var ix, id uintptr
		for ; n >= 4; n -= 4 {
			v0, v1 := *simdStrideAt(xp, ix), *simdStrideAt(xp, ix+sx)
			v2, v3 := *simdStrideAt(xp, ix+2*sx), *simdStrideAt(xp, ix+3*sx)
			*simdStrideAt(dp, id) = alpha * v0
			*simdStrideAt(dp, id+sd) = alpha * v1
			*simdStrideAt(dp, id+2*sd) = alpha * v2
			*simdStrideAt(dp, id+3*sd) = alpha * v3
			ix, id = ix+4*sx, id+4*sd
		}
		for ; n > 0; n-- {
			*simdStrideAt(dp, id) = alpha * *simdStrideAt(xp, ix)
			ix, id = ix+sx, id+sd
		}
		return
	}

	var ix, idst uintptr
	for ; n >= 4; n -= 4 {
		dst[idst] = alpha * x[ix]
		dst[idst+incDst] = alpha * x[ix+incX]
		dst[idst+2*incDst] = alpha * x[ix+2*incX]
		dst[idst+3*incDst] = alpha * x[ix+3*incX]
		ix += 4 * incX
		idst += 4 * incDst
	}
	for ; n > 0; n-- {
		dst[idst] = alpha * x[ix]
		ix += incX
		idst += incDst
	}
}

func sumPortableEntrySIMD(x []float64) float64 {
	if scalarStridesSIMD && !simd.Emulated() && len(x) < 128 {
		var result float64
		if len(x) >= 32 && simd.VectorBits() >= 256 {
			result = sumMediumHardwareSIMD(x)
		} else {
			result = sumShortHardwareSIMD(x)
		}
		if math.Float64bits(result)&0x7ff0000000000000 != 0x7ff0000000000000 {
			return result
		}
	}
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	width := acc.Len()
	for len(x) >= 4*width {
		acc = simd.LoadFloat64s(x[:width]).Add(acc)
		acc1 = simd.LoadFloat64s(x[width : 2*width]).Add(acc1)
		acc2 = simd.LoadFloat64s(x[2*width : 3*width]).Add(acc2)
		acc3 = simd.LoadFloat64s(x[3*width : 4*width]).Add(acc3)
		x = x[4*width:]
	}
	acc = acc.Add(acc1).Add(acc2.Add(acc3))
	for len(x) >= width {
		acc = simd.LoadFloat64s(x[:width]).Add(acc)
		x = x[width:]
	}
	sum := reduceF64(acc)
	for _, value := range x {
		sum += value
	}
	return sum
}

func sumOriginalSIMD(x []float64) float64 {
	acc := simd.BroadcastFloat64s(0)
	acc1, acc2, acc3 := acc, acc, acc
	width := acc.Len()
	for len(x) >= 4*width {
		acc = simd.LoadFloat64s(x[:width]).Add(acc)
		acc1 = simd.LoadFloat64s(x[width : 2*width]).Add(acc1)
		acc2 = simd.LoadFloat64s(x[2*width : 3*width]).Add(acc2)
		acc3 = simd.LoadFloat64s(x[3*width : 4*width]).Add(acc3)
		x = x[4*width:]
	}
	acc = acc.Add(acc1).Add(acc2.Add(acc3))
	for len(x) >= width {
		acc = simd.LoadFloat64s(x[:width]).Add(acc)
		x = x[width:]
	}
	sum := reduceF64(acc)
	for _, value := range x {
		sum += value
	}
	return sum
}

func reduceF64(value simd.Float64s) float64 {
	width := value.Len()
	lanes := make([]float64, width)
	value.Store(lanes[:])
	var sum float64
	for _, lane := range lanes[:width] {
		sum += lane
	}
	return sum
}

func gerPortableSIMD(m, n uintptr, alpha float64, x []float64, incX uintptr, y []float64, incY uintptr, a []float64, lda uintptr) {
	var ix, iy uintptr
	if int(incX) < 0 {
		ix = uintptr(-int(m-1) * int(incX))
	}
	if int(incY) < 0 {
		iy = uintptr(-int(n-1) * int(incY))
	}
	// Reuse each vector of y across four independent rows. Retain the
	// sequential path when a write can change a later input.
	if incY == 1 && simdMatrixDisjoint(a, x) && simdMatrixDisjoint(a, y) {
		width := simd.BroadcastFloat64s(0).Len()
		cols := int(n)
		row := uintptr(0)
		for ; row+4 <= m; row += 4 {
			a0 := a[row*lda : row*lda+n : row*lda+n]
			a1 := a[(row+1)*lda : (row+1)*lda+n : (row+1)*lda+n]
			a2 := a[(row+2)*lda : (row+2)*lda+n : (row+2)*lda+n]
			a3 := a[(row+3)*lda : (row+3)*lda+n : (row+3)*lda+n]
			s0, s1 := alpha*x[ix], alpha*x[ix+incX]
			s2, s3 := alpha*x[ix+2*incX], alpha*x[ix+3*incX]
			x0, x1 := simd.BroadcastFloat64s(s0), simd.BroadcastFloat64s(s1)
			x2, x3 := simd.BroadcastFloat64s(s2), simd.BroadcastFloat64s(s3)
			yv := y[:cols:cols]
			j := 0
			for ; j+width <= cols; j += width {
				v := simd.LoadFloat64s(yv[j : j+width])
				v.Mul(x0).Add(simd.LoadFloat64s(a0[j : j+width])).Store(a0[j : j+width])
				v.Mul(x1).Add(simd.LoadFloat64s(a1[j : j+width])).Store(a1[j : j+width])
				v.Mul(x2).Add(simd.LoadFloat64s(a2[j : j+width])).Store(a2[j : j+width])
				v.Mul(x3).Add(simd.LoadFloat64s(a3[j : j+width])).Store(a3[j : j+width])
			}
			for ; j < cols; j++ {
				v := yv[j]
				a0[j] += s0 * v
				a1[j] += s1 * v
				a2[j] += s2 * v
				a3[j] += s3 * v
			}
			ix += 4 * incX
		}
		for ; row < m; row++ {
			av := a[row*lda : row*lda+n : row*lda+n]
			yv := y[:cols:cols]
			scale := alpha * x[ix]
			xv := simd.BroadcastFloat64s(scale)
			j := 0
			for ; j+width <= cols; j += width {
				simd.LoadFloat64s(yv[j : j+width]).Mul(xv).Add(simd.LoadFloat64s(av[j : j+width])).Store(av[j : j+width])
			}
			for ; j < cols; j++ {
				v := yv[j]
				av[j] += scale * v
			}
			ix += incX
		}
		return
	}
	for row := uintptr(0); row < m; row++ {
		AxpyIncSIMD(alpha*x[ix], y, a[row*lda:row*lda+n], n, incY, 1, iy, 0)
		ix += incX
	}
}

func simdMatrixDisjoint(a, b []float64) bool {
	aStart := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	bStart := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	return aStart+uintptr(len(a))*8 <= bStart || bStart+uintptr(len(b))*8 <= aStart
}

func gemvNPortableSIMD(m, n uintptr, alpha float64, a []float64, lda uintptr, x []float64, incX uintptr, beta float64, y []float64, incY uintptr) {
	var ix, iy uintptr
	if int(incX) < 0 {
		ix = uintptr(-int(n-1) * int(incX))
	}
	if int(incY) < 0 {
		iy = uintptr(-int(m-1) * int(incY))
	}
	// Row blocking shares x loads and gives each accumulator an independent
	// dependency chain. Overlapping inputs use the sequential fallback below.
	if incX == 1 && simdMatrixDisjoint(y, x) && simdMatrixDisjoint(y, a) {
		width := simd.BroadcastFloat64s(0).Len()
		cols := int(n)
		row := uintptr(0)
		for ; row+4 <= m; row += 4 {
			a0 := a[row*lda : row*lda+n : row*lda+n]
			a1 := a[(row+1)*lda : (row+1)*lda+n : (row+1)*lda+n]
			a2 := a[(row+2)*lda : (row+2)*lda+n : (row+2)*lda+n]
			a3 := a[(row+3)*lda : (row+3)*lda+n : (row+3)*lda+n]
			xv := x[:cols:cols]
			d0 := simd.BroadcastFloat64s(0)
			d1, d2, d3 := d0, d0, d0
			j := 0
			for ; j+width <= cols; j += width {
				v := simd.LoadFloat64s(xv[j : j+width])
				d0 = simd.LoadFloat64s(a0[j : j+width]).Mul(v).Add(d0)
				d1 = simd.LoadFloat64s(a1[j : j+width]).Mul(v).Add(d1)
				d2 = simd.LoadFloat64s(a2[j : j+width]).Mul(v).Add(d2)
				d3 = simd.LoadFloat64s(a3[j : j+width]).Mul(v).Add(d3)
			}
			s0, s1 := reduceF64(d0), reduceF64(d1)
			s2, s3 := reduceF64(d2), reduceF64(d3)
			for ; j < cols; j++ {
				v := xv[j]
				s0 += a0[j] * v
				s1 += a1[j] * v
				s2 += a2[j] * v
				s3 += a3[j] * v
			}
			if beta == 0 {
				y[iy] = alpha * s0
				y[iy+incY] = alpha * s1
				y[iy+2*incY] = alpha * s2
				y[iy+3*incY] = alpha * s3
			} else {
				y[iy] = beta*y[iy] + alpha*s0
				y[iy+incY] = beta*y[iy+incY] + alpha*s1
				y[iy+2*incY] = beta*y[iy+2*incY] + alpha*s2
				y[iy+3*incY] = beta*y[iy+3*incY] + alpha*s3
			}
			iy += 4 * incY
		}
		for ; row < m; row++ {
			dot := DotUnitarySIMD(x[:cols:cols], a[row*lda:row*lda+n])
			if beta == 0 {
				y[iy] = alpha * dot
			} else {
				y[iy] = beta*y[iy] + alpha*dot
			}
			iy += incY
		}
		return
	}
	for row := uintptr(0); row < m; row++ {
		dot := DotIncSIMD(x, a[row*lda:row*lda+n], n, incX, 1, ix, 0)
		if beta == 0 {
			y[iy] = alpha * dot
		} else {
			y[iy] = beta*y[iy] + alpha*dot
		}
		iy += incY
	}
}

func gemvTPortableSIMD(m, n uintptr, alpha float64, a []float64, lda uintptr, x []float64, incX uintptr, beta float64, y []float64, incY uintptr) {
	var ix, iy uintptr
	if int(incX) < 0 {
		ix = uintptr(-int(m-1) * int(incX))
	}
	if int(incY) < 0 {
		iy = uintptr(-int(n-1) * int(incY))
	}
	if beta == 0 {
		index := iy
		for col := uintptr(0); col < n; col++ {
			y[index] = 0
			index += incY
		}
	} else if incY == 1 {
		scalUnitaryOriginalSIMD(beta, y[:n])
	} else if int(incY) < 0 {
		ScalIncSIMD(beta, y, n, uintptr(-int(incY)))
	} else {
		ScalIncSIMD(beta, y, n, incY)
	}
	// Keep each output vector in registers while applying four matrix rows.
	// This reduces y traffic without changing the order of its updates.
	if incY == 1 && simdMatrixDisjoint(y, x) && simdMatrixDisjoint(y, a) {
		width := simd.BroadcastFloat64s(0).Len()
		cols := int(n)
		row := uintptr(0)
		for ; row+4 <= m; row += 4 {
			a0 := a[row*lda : row*lda+n : row*lda+n]
			a1 := a[(row+1)*lda : (row+1)*lda+n : (row+1)*lda+n]
			a2 := a[(row+2)*lda : (row+2)*lda+n : (row+2)*lda+n]
			a3 := a[(row+3)*lda : (row+3)*lda+n : (row+3)*lda+n]
			s0, s1 := alpha*x[ix], alpha*x[ix+incX]
			s2, s3 := alpha*x[ix+2*incX], alpha*x[ix+3*incX]
			x0, x1 := simd.BroadcastFloat64s(s0), simd.BroadcastFloat64s(s1)
			x2, x3 := simd.BroadcastFloat64s(s2), simd.BroadcastFloat64s(s3)
			yv := y[:cols:cols]
			j := 0
			for ; j+width <= cols; j += width {
				v := simd.LoadFloat64s(yv[j : j+width])
				v = simd.LoadFloat64s(a0[j : j+width]).Mul(x0).Add(v)
				v = simd.LoadFloat64s(a1[j : j+width]).Mul(x1).Add(v)
				v = simd.LoadFloat64s(a2[j : j+width]).Mul(x2).Add(v)
				v = simd.LoadFloat64s(a3[j : j+width]).Mul(x3).Add(v)
				v.Store(yv[j : j+width])
			}
			for ; j < cols; j++ {
				yv[j] += s0 * a0[j]
				yv[j] += s1 * a1[j]
				yv[j] += s2 * a2[j]
				yv[j] += s3 * a3[j]
			}
			ix += 4 * incX
		}
		for ; row < m; row++ {
			av := a[row*lda : row*lda+n : row*lda+n]
			yv := y[:cols:cols]
			scale := alpha * x[ix]
			xv := simd.BroadcastFloat64s(scale)
			for len(yv) >= 4*width {
				av4 := av[:4*width]
				a0 := simd.LoadFloat64s(av4[:width])
				a1 := simd.LoadFloat64s(av4[width : 2*width])
				a2 := simd.LoadFloat64s(av4[2*width : 3*width])
				a3 := simd.LoadFloat64s(av4[3*width:])
				y0 := simd.LoadFloat64s(yv[:width])
				y1 := simd.LoadFloat64s(yv[width : 2*width])
				y2 := simd.LoadFloat64s(yv[2*width : 3*width])
				y3 := simd.LoadFloat64s(yv[3*width : 4*width])
				a0.Mul(xv).Add(y0).Store(yv[:width])
				a1.Mul(xv).Add(y1).Store(yv[width : 2*width])
				a2.Mul(xv).Add(y2).Store(yv[2*width : 3*width])
				a3.Mul(xv).Add(y3).Store(yv[3*width : 4*width])
				yv, av = yv[4*width:], av[4*width:]
			}
			for len(yv) >= width {
				simd.LoadFloat64s(av).Mul(xv).Add(simd.LoadFloat64s(yv)).Store(yv)
				yv, av = yv[width:], av[width:]
			}
			for j, v := range av {
				yv[j] += scale * v
			}
			ix += incX
		}
		return
	}
	for row := uintptr(0); row < m; row++ {
		AxpyIncSIMD(alpha*x[ix], a[row*lda:row*lda+n], y, n, 1, incY, 0, iy)
		ix += incX
	}
}

func simdSlicesCompatible(a, b []float64) bool {
	if len(a) == 0 || len(b) == 0 {
		return true
	}
	aStart := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	bStart := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	if aStart == bStart {
		return true
	}
	aEnd := aStart + uintptr(len(a))*unsafe.Sizeof(a[0])
	bEnd := bStart + uintptr(len(b))*unsafe.Sizeof(b[0])
	return aEnd <= bStart || bEnd <= aStart
}
