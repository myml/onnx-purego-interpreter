//go:build goexperiment.simd && amd64

package ops

import "simd/archsimd"

// 本文件实现 Add/Sub/Mul/Div 的 256-bit AVX2 同形状/标量广播快速路径。
// 仅用于 GOEXPERIMENT=simd && amd64；NumPy/ONNX 逐元素运算的加法、乘法、
// 减法和除法与标量逐元素顺序无关（每个元素独立），结果与标量逐位一致（除法
// 使用 divps/divss 同一舍入）。默认构建由 binary_simd_fallback.go 桩返回 false。

func simdBinarySameShapeF32(op binaryOpKind, a, b, dst []float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	switch op {
	case binaryAdd:
		forEachRangeParallel(len(a), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(a[i : i+8 : i+8])
				y := archsimd.LoadFloat32x8Slice(b[i : i+8 : i+8])
				x.Add(y).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = a[i] + b[i]
			}
		})
	case binarySub:
		forEachRangeParallel(len(a), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(a[i : i+8 : i+8])
				y := archsimd.LoadFloat32x8Slice(b[i : i+8 : i+8])
				x.Sub(y).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = a[i] - b[i]
			}
		})
	case binaryMul:
		forEachRangeParallel(len(a), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(a[i : i+8 : i+8])
				y := archsimd.LoadFloat32x8Slice(b[i : i+8 : i+8])
				x.Mul(y).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = a[i] * b[i]
			}
		})
	case binaryDiv:
		forEachRangeParallel(len(a), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(a[i : i+8 : i+8])
				y := archsimd.LoadFloat32x8Slice(b[i : i+8 : i+8])
				x.Div(y).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = a[i] / b[i]
			}
		})
	default:
		return false
	}
	return true
}

func simdBinaryScalarF32(op binaryOpKind, scalar float32, src, dst []float32, scalarLeft bool, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	sV := archsimd.BroadcastFloat32x8(scalar)
	switch op {
	case binaryAdd:
		forEachRangeParallel(len(src), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
				x.Add(sV).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = src[i] + scalar
			}
		})
	case binarySub:
		forEachRangeParallel(len(src), workers, func(lo, hi int) {
			i := lo
			if scalarLeft {
				for ; i+7 < hi; i += 8 {
					x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
					sV.Sub(x).StoreSlice(dst[i : i+8 : i+8])
				}
				for ; i < hi; i++ {
					dst[i] = scalar - src[i]
				}
				return
			}
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
				x.Sub(sV).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = src[i] - scalar
			}
		})
	case binaryMul:
		forEachRangeParallel(len(src), workers, func(lo, hi int) {
			i := lo
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
				x.Mul(sV).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = src[i] * scalar
			}
		})
	case binaryDiv:
		forEachRangeParallel(len(src), workers, func(lo, hi int) {
			i := lo
			if scalarLeft {
				for ; i+7 < hi; i += 8 {
					x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
					sV.Div(x).StoreSlice(dst[i : i+8 : i+8])
				}
				for ; i < hi; i++ {
					dst[i] = scalar / src[i]
				}
				return
			}
			for ; i+7 < hi; i += 8 {
				x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
				x.Div(sV).StoreSlice(dst[i : i+8 : i+8])
			}
			for ; i < hi; i++ {
				dst[i] = src[i] / scalar
			}
		})
	default:
		return false
	}
	return true
}
