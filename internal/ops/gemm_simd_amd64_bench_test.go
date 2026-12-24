//go:build goexperiment.simd && amd64

package ops

import (
	"fmt"
	"math/rand"
	"testing"
)

// 本文件只在 GOEXPERIMENT=simd && amd64 构建中编译：直接对比标量微内核与
// archsimd 4x8/2x8/1x8 微内核的 ns/op 与 GFLOP/s（无分配）。

func simdBenchMicro4x8(b *testing.B, K int, useSIMD bool) {
	rng := rand.New(rand.NewSource(46))
	A := simdTestRandF32(rng, 4*K)
	B := simdTestRandF32(rng, K*8)
	C := make([]float32, 4*8)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if useSIMD {
			microKernel4x8SIMD(A, B, C, 0, 0, 0, K, K, 8, 8)
		} else {
			microKernel4x8(A, B, C, 0, 0, 0, K, K, 8, 8)
		}
	}
	b.StopTimer()
	if el := b.Elapsed().Seconds(); el > 0 {
		b.ReportMetric(2*4*8*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

func simdBenchMicroPacked4x8(b *testing.B, K int, useSIMD bool) {
	rng := rand.New(rand.NewSource(47))
	A := simdTestRandF32(rng, 4*K)
	B := simdTestRandF32(rng, K*8)
	pb := PackMatMulB(B, K, 8)
	C := make([]float32, 4*8)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if useSIMD {
			microKernelPacked4x8SIMD(A, pb.Data, C, 0, 0, 0, K, K, 8)
		} else {
			microKernelPacked4x8(A, pb.Data, C, 0, 0, 0, K, K, 8, 8)
		}
	}
	b.StopTimer()
	if el := b.Elapsed().Seconds(); el > 0 {
		b.ReportMetric(2*4*8*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

// BenchmarkSIMDMicroKernel4x8UseSIMD 对比 tiled 4x8 微内核标量 vs SIMD。
func BenchmarkSIMDMicroKernel4x8UseSIMD(b *testing.B) {
	if !simdCPUAvailable() {
		b.Skip("CPU 不支持 AVX2+FMA")
	}
	for _, K := range []int{128, 256} {
		b.Run(fmt.Sprintf("K=%d/scalar", K), func(b *testing.B) { simdBenchMicro4x8(b, K, false) })
		b.Run(fmt.Sprintf("K=%d/simd", K), func(b *testing.B) { simdBenchMicro4x8(b, K, true) })
	}
}

// BenchmarkSIMDMicroKernelPacked4x8UseSIMD 对比 packed 4x8 微内核标量 vs SIMD。
func BenchmarkSIMDMicroKernelPacked4x8UseSIMD(b *testing.B) {
	if !simdCPUAvailable() {
		b.Skip("CPU 不支持 AVX2+FMA")
	}
	for _, K := range []int{128, 256} {
		b.Run(fmt.Sprintf("K=%d/scalar", K), func(b *testing.B) { simdBenchMicroPacked4x8(b, K, false) })
		b.Run(fmt.Sprintf("K=%d/simd", K), func(b *testing.B) { simdBenchMicroPacked4x8(b, K, true) })
	}
}
