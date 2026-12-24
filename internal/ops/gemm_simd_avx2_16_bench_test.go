//go:build goexperiment.simd && amd64

package ops

import (
	"fmt"
	"math/rand"
	"testing"
)

// 本文件对比 4x8 与 4x16 SIMD 微内核的吞吐（无分配），验证 16 列版本
// 通过减少 Broadcast/调用次数带来的收益。仅在 GOEXPERIMENT=simd && amd64 编译。

func simdBenchMicro4x8K(b *testing.B, K int) {
	rng := rand.New(rand.NewSource(61))
	A := simdTestRandF32(rng, 4*K)
	B := simdTestRandF32(rng, K*8)
	C := make([]float32, 4*8)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		microKernel4x8SIMD(A, B, C, 0, 0, 0, K, K, 8, 8)
	}
	b.StopTimer()
	if el := b.Elapsed().Seconds(); el > 0 {
		b.ReportMetric(2*4*8*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

func simdBenchMicro4x16K(b *testing.B, K int) {
	rng := rand.New(rand.NewSource(62))
	A := simdTestRandF32(rng, 4*K)
	B := simdTestRandF32(rng, K*16)
	C := make([]float32, 4*16)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		microKernel4x16SIMD(A, B, C, 0, 0, 0, K, K, 16, 16)
	}
	b.StopTimer()
	if el := b.Elapsed().Seconds(); el > 0 {
		b.ReportMetric(2*4*16*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

// BenchmarkSIMDMicroKernel4x8vs4x16 同 K 下直接对比 4x8 与 4x16。
func BenchmarkSIMDMicroKernel4x8vs4x16(b *testing.B) {
	if !simdCPUAvailable() {
		b.Skip("CPU 不支持 AVX2+FMA")
	}
	for _, K := range []int{128, 256} {
		b.Run(fmt.Sprintf("K=%d/4x8", K), func(b *testing.B) { simdBenchMicro4x8K(b, K) })
		b.Run(fmt.Sprintf("K=%d/4x16", K), func(b *testing.B) { simdBenchMicro4x16K(b, K) })
	}
}
