//go:build goexperiment.simd && amd64

package ops

import (
	"math"
	"math/rand"
	"testing"
)

// 本文件直接验证 elementwise/activation 的 AVX2 快速路径（含尾部、并行分段、
// 特殊值 -0/NaN/Inf）与标量语义一致。仅在 GOEXPERIMENT=simd && amd64 编译。

func activationSIMDTestInput(n int, seed int64) []float32 {
	special := []float32{0, float32(math.Copysign(0, -1)), 1, -1, 3.5, -2.25, 100, -100,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())}
	out := make([]float32, n)
	rng := rand.New(rand.NewSource(seed))
	for i := range out {
		if i < len(special) {
			out[i] = special[i]
			continue
		}
		out[i] = rng.Float32()*6 - 3
	}
	return out
}

func TestActivationSIMDHelpers(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 17, 31, 33, 100} {
		src := activationSIMDTestInput(n, int64(700+n))

		// reluDense 语义：>0 保留，否则 0。
		wantRelu := make([]float32, n)
		for i, v := range src {
			if v > 0 {
				wantRelu[i] = v
			}
		}
		for _, workers := range []int{1, 4} {
			dst := make([]float32, n)
			for i := range dst {
				dst[i] = -12345 // 确认 helper 覆盖所有输出
			}
			if !simdReluCopyF32(src, dst, workers) {
				t.Fatal("simdReluCopyF32 返回 false")
			}
			activationSIMDTestCheck(t, "reluCopy", dst, wantRelu, true)
		}

		// FusedConv relu 语义：<0 归零（-0/NaN 保留）。
		wantClamp := append([]float32(nil), src...)
		for i, v := range wantClamp {
			if v < 0 {
				wantClamp[i] = 0
			}
		}
		for _, workers := range []int{1, 4} {
			got := append([]float32(nil), src...)
			if !simdReluInplaceF32(got, workers) {
				t.Fatal("simdReluInplaceF32 返回 false")
			}
			activationSIMDTestCheck(t, "reluClamp", got, wantClamp, true)
		}

		// LeakyRelu：>=0 保留，否则 *alpha。
		const alpha = float32(0.2)
		wantLeaky := make([]float32, n)
		for i, v := range src {
			if v >= 0 {
				wantLeaky[i] = v
			} else {
				wantLeaky[i] = v * alpha
			}
		}
		dst := make([]float32, n)
		if !simdLeakyReluCopyF32(src, dst, alpha) {
			t.Fatal("simdLeakyReluCopyF32 返回 false")
		}
		activationSIMDTestCheck(t, "leakyCopy", dst, wantLeaky, true)
		for _, workers := range []int{1, 4} {
			got := append([]float32(nil), src...)
			if !simdLeakyReluInplaceF32(got, alpha, workers) {
				t.Fatal("simdLeakyReluInplaceF32 返回 false")
			}
			activationSIMDTestCheck(t, "leakyInplace", got, wantLeaky, true)
		}

		// clip：先 <lo 再 >hi。
		const lo, hi = float32(-2), float32(3)
		wantClip := make([]float32, n)
		for i, v := range src {
			if v < lo {
				wantClip[i] = lo
			} else if v > hi {
				wantClip[i] = hi
			} else {
				wantClip[i] = v
			}
		}
		for _, workers := range []int{1, 4} {
			got := append([]float32(nil), src...)
			if !simdClipInplaceF32(got, lo, hi, workers) {
				t.Fatal("simdClipInplaceF32 返回 false")
			}
			activationSIMDTestCheck(t, "clip", got, wantClip, true)
		}

		// post_scale/post_bias（乘法后加法；允许极小的 FMA/舍入差异）。
		const scale, bias = float32(1.25), float32(-0.5)
		wantAff := make([]float32, n)
		for i, v := range src {
			wantAff[i] = v*scale + bias
		}
		for _, workers := range []int{1, 4} {
			got := append([]float32(nil), src...)
			if !simdAffineInplaceF32(got, scale, bias, workers) {
				t.Fatal("simdAffineInplaceF32 返回 false")
			}
			activationSIMDTestCheck(t, "affine", got, wantAff, false)
		}
	}
}
