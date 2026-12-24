//go:build goexperiment.simd && amd64

package ops

import "simd/archsimd"

// 本文件提供 elementwise / activation 的 256-bit AVX2+FMA 快速路径。
// 仅在 GOEXPERIMENT=simd && amd64 构建中编译；默认构建由
// activation_simd_fallback.go 的同名桩返回 false，调用方继续走标量循环。
// 只在 activeActConfig/activeConvConfig 的 SIMDEnabled() 为 true（即
// UseSIMD 开启且 CPU 支持 AVX2+FMA）时由调用方选用；尾部保留标量语义。

// simdLeakyReluCopyF32: dst[i] = src[i] (src[i] >= 0) else src[i]*alpha。
// 用 Merge 保持 -0/NaN 与标量条件分支一致：x>=0 保留 x，否则取 x*alpha。
func simdLeakyReluCopyF32(src, dst []float32, alpha float32) bool {
	if !simdCPUAvailable() {
		return false
	}
	zero := archsimd.BroadcastFloat32x8(0)
	av := archsimd.BroadcastFloat32x8(alpha)
	i := 0
	for ; i+7 < len(src); i += 8 {
		x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
		out := x.Merge(x.Mul(av), x.GreaterEqual(zero))
		out.StoreSlice(dst[i : i+8 : i+8])
	}
	for ; i < len(src); i++ {
		v := src[i]
		if v >= 0 {
			dst[i] = v
		} else {
			dst[i] = v * alpha
		}
	}
	return true
}

// simdReluCopyF32: dst[i] = src[i] if src[i] > 0 else 0（与 reluDense 标量一致）。
// 支持按 workers 分段并行；每段内向量化，尾部标量。
func simdReluCopyF32(src, dst []float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	zero := archsimd.BroadcastFloat32x8(0)
	forEachRangeParallel(len(src), workers, func(lo, hi int) {
		i := lo
		for ; i+7 < hi; i += 8 {
			x := archsimd.LoadFloat32x8Slice(src[i : i+8 : i+8])
			out := x.Merge(zero, x.Greater(zero))
			out.StoreSlice(dst[i : i+8 : i+8])
		}
		for ; i < hi; i++ {
			if v := src[i]; v > 0 {
				dst[i] = v
			} else {
				dst[i] = 0
			}
		}
	})
	return true
}

// simdReluInplaceF32: data[i] = data[i] if data[i] >= 0 else 0（FusedConv relu 语义）。
func simdReluInplaceF32(data []float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	zero := archsimd.BroadcastFloat32x8(0)
	forEachRangeParallel(len(data), workers, func(lo, hi int) {
		i := lo
		for ; i+7 < hi; i += 8 {
			x := archsimd.LoadFloat32x8Slice(data[i : i+8 : i+8])
			out := zero.Merge(x, x.Less(zero))
			out.StoreSlice(data[i : i+8 : i+8])
		}
		for ; i < hi; i++ {
			if data[i] < 0 {
				data[i] = 0
			}
		}
	})
	return true
}

// simdLeakyReluInplaceF32: data[i] = data[i] if data[i] >= 0 else data[i]*alpha。
func simdLeakyReluInplaceF32(data []float32, alpha float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	zero := archsimd.BroadcastFloat32x8(0)
	av := archsimd.BroadcastFloat32x8(alpha)
	forEachRangeParallel(len(data), workers, func(lo, hi int) {
		i := lo
		for ; i+7 < hi; i += 8 {
			x := archsimd.LoadFloat32x8Slice(data[i : i+8 : i+8])
			out := x.Merge(x.Mul(av), x.GreaterEqual(zero))
			out.StoreSlice(data[i : i+8 : i+8])
		}
		for ; i < hi; i++ {
			if data[i] < 0 {
				data[i] *= alpha
			}
		}
	})
	return true
}

// simdClipInplaceF32: 逐元素 clip 到 [lo, hi]（与 FusedConv clip 标量
// 先判 v<lo 再判 v>hi 的顺序一致，包括 NaN/边界）。
func simdClipInplaceF32(data []float32, lo, hi float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	loV := archsimd.BroadcastFloat32x8(lo)
	hiV := archsimd.BroadcastFloat32x8(hi)
	forEachRangeParallel(len(data), workers, func(l, h int) {
		i := l
		for ; i+7 < h; i += 8 {
			x := archsimd.LoadFloat32x8Slice(data[i : i+8 : i+8])
			// v<lo ? lo : v
			y := loV.Merge(x, x.Less(loV))
			// y>hi ? hi : y（Merge: mask 为 true 保留 receiver，false 取参数）
			y = hiV.Merge(y, y.Greater(hiV))
			y.StoreSlice(data[i : i+8 : i+8])
		}
		for ; i < h; i++ {
			if data[i] < lo {
				data[i] = lo
			} else if data[i] > hi {
				data[i] = hi
			}
		}
	})
	return true
}

// simdAffineInplaceF32: data[i] = data[i]*scale + bias（FusedConv post_scale/bias）。
func simdAffineInplaceF32(data []float32, scale, bias float32, workers int) bool {
	if !simdCPUAvailable() {
		return false
	}
	sV := archsimd.BroadcastFloat32x8(scale)
	bV := archsimd.BroadcastFloat32x8(bias)
	forEachRangeParallel(len(data), workers, func(lo, hi int) {
		i := lo
		for ; i+7 < hi; i += 8 {
			x := archsimd.LoadFloat32x8Slice(data[i : i+8 : i+8])
			out := x.Mul(sV).Add(bV)
			out.StoreSlice(data[i : i+8 : i+8])
		}
		for ; i < hi; i++ {
			data[i] = data[i]*scale + bias
		}
	})
	return true
}
