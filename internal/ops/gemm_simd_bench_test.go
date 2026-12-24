package ops

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"
)

// 本文件不依赖 GOEXPERIMENT=simd：
// - 默认构建下 UseSIMD=true/false 都走纯 Go 标量内核（UseSIMD=true 子基准会 Skip）；
// - GOEXPERIMENT=simd 构建且 CPU 支持 AVX2+FMA 时，UseSIMD=true 走 SIMD，
//   UseSIMD=false 走标量，用于 A/B 与回退验证。
// 运行：go test ./internal/ops -run '^$' -bench 'BenchmarkSIMDGEMM' -benchtime=1s

var simdBenchTiledShapes = []struct {
	name    string
	M, N, K int
}{
	{"512x512x512", 512, 512, 512},
	{"128x1024x1024", 128, 1024, 1024},
	{"64x3136x576", 64, 3136, 576},
}

var simdBenchPackedShapes = []struct {
	name    string
	M, N, K int
	workers int
}{
	{"1x1024x1024", 1, 1024, 1024, 4}, // M<8: 串行（decode 路径）
	{"4x1024x1024", 4, 1024, 1024, 4}, // M<8: 串行
	{"128x1024x1024", 128, 1024, 1024, 1},
	{"128x1024x1024", 128, 1024, 1024, 4},
	{"512x512x512", 512, 512, 512, 4},
	{"64x3136x576", 64, 3136, 576, 4},
}

func simdBenchGEMM(b *testing.B, M, N, K int, fn func(A, B, C []float32)) {
	rng := rand.New(rand.NewSource(42))
	A := simdTestRandF32(rng, M*K)
	B := simdTestRandF32(rng, K*N)
	C := make([]float32, M*N)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		clear(C)
		fn(A, B, C)
	}
	b.StopTimer()
	el := b.Elapsed().Seconds()
	if el > 0 {
		b.ReportMetric(2*float64(M)*float64(N)*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

func simdBenchPackedGEMM(b *testing.B, M, N, K, workers int, fn func(A []float32, pb *PackedB, C []float32)) {
	rng := rand.New(rand.NewSource(43))
	A := simdTestRandF32(rng, M*K)
	B := simdTestRandF32(rng, K*N)
	pb := PackMatMulB(B, K, N)
	C := make([]float32, M*N)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		clear(C)
		fn(A, pb, C)
	}
	b.StopTimer()
	el := b.Elapsed().Seconds()
	if el > 0 {
		b.ReportMetric(2*float64(M)*float64(N)*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
	}
}

// BenchmarkSIMDGEMMTiledUseSIMD 对比 tiled GEMM 的 UseSIMD=false(标量) 与
// UseSIMD=true(SIMD，若可用)。默认构建只有 UseSIMD=false 子基准。
func BenchmarkSIMDGEMMTiledUseSIMD(b *testing.B) {
	kcOff := DefaultKernelConfig()
	kcOff.UseSIMD = false
	kcOn := DefaultKernelConfig()
	for _, s := range simdBenchTiledShapes {
		b.Run(s.name+"/UseSIMD=false", func(b *testing.B) {
			simdBenchGEMM(b, s.M, s.N, s.K, func(A, B, C []float32) {
				gemmF32Auto(A, B, C, s.M, s.N, s.K, kcOff)
			})
		})
		b.Run(s.name+"/UseSIMD=true", func(b *testing.B) {
			if !kcOn.SIMDEnabled() {
				b.Skip("SIMD absent in this build/CPU (default fallback)")
			}
			simdBenchGEMM(b, s.M, s.N, s.K, func(A, B, C []float32) {
				gemmF32Auto(A, B, C, s.M, s.N, s.K, kcOn)
			})
		})
	}
}

// BenchmarkSIMDGEMMTiledParallelUseSIMD 对比列条带并行 tiled GEMM。
func BenchmarkSIMDGEMMTiledParallelUseSIMD(b *testing.B) {
	kcOff := DefaultKernelConfig()
	kcOff.UseSIMD = false
	kcOn := DefaultKernelConfig()
	workers := min(4, runtime.GOMAXPROCS(0))
	for _, s := range []struct {
		name    string
		M, N, K int
	}{
		{"256x1024x1024", 256, 1024, 1024},
		{"64x3136x576", 64, 3136, 576},
	} {
		b.Run(fmt.Sprintf("%s/w%d/UseSIMD=false", s.name, workers), func(b *testing.B) {
			simdBenchGEMM(b, s.M, s.N, s.K, func(A, B, C []float32) {
				gemmF32ParallelColsAuto(A, B, C, s.M, s.N, s.K, workers, kcOff)
			})
		})
		b.Run(fmt.Sprintf("%s/w%d/UseSIMD=true", s.name, workers), func(b *testing.B) {
			if !kcOn.SIMDEnabled() {
				b.Skip("SIMD absent in this build/CPU (default fallback)")
			}
			simdBenchGEMM(b, s.M, s.N, s.K, func(A, B, C []float32) {
				gemmF32ParallelColsAuto(A, B, C, s.M, s.N, s.K, workers, kcOn)
			})
		})
	}
}

// BenchmarkSIMDGEMMPackedUseSIMD 对比 packed 权重 GEMM（lowering 后的 MatMul
// 常量权重路径）：覆盖 M=1/4 decode（串行）、单 worker 与 4 worker 并行。
func BenchmarkSIMDGEMMPackedUseSIMD(b *testing.B) {
	kcOff := DefaultKernelConfig()
	kcOff.UseSIMD = false
	kcOn := DefaultKernelConfig()
	for _, s := range simdBenchPackedShapes {
		workers := min(s.workers, runtime.GOMAXPROCS(0))
		name := fmt.Sprintf("%s/w%d", s.name, workers)
		b.Run(name+"/UseSIMD=false", func(b *testing.B) {
			simdBenchPackedGEMM(b, s.M, s.N, s.K, workers, func(A []float32, pb *PackedB, C []float32) {
				gemmF32PackedParallelAuto(A, pb, C, s.M, workers, kcOff)
			})
		})
		b.Run(name+"/UseSIMD=true", func(b *testing.B) {
			if !kcOn.SIMDEnabled() {
				b.Skip("SIMD absent in this build/CPU (default fallback)")
			}
			simdBenchPackedGEMM(b, s.M, s.N, s.K, workers, func(A []float32, pb *PackedB, C []float32) {
				gemmF32PackedParallelAuto(A, pb, C, s.M, workers, kcOn)
			})
		})
	}
}

// BenchmarkSIMDMicroKernelScalar 是默认构建也能跑的标量微内核基线（4x8 与
// packed 4x8）；SIMD 构建中与 BenchmarkSIMDMicroKernel*UseSIMD 的 scalar 子基准一致。
func BenchmarkSIMDMicroKernelScalar(b *testing.B) {
	for _, K := range []int{128, 256} {
		b.Run(fmt.Sprintf("4x8_K=%d", K), func(b *testing.B) {
			rng := rand.New(rand.NewSource(46))
			A := simdTestRandF32(rng, 4*K)
			B := simdTestRandF32(rng, K*8)
			C := make([]float32, 4*8)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				microKernel4x8(A, B, C, 0, 0, 0, K, K, 8, 8)
			}
			b.StopTimer()
			if el := b.Elapsed().Seconds(); el > 0 {
				b.ReportMetric(2*4*8*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
			}
		})
		b.Run(fmt.Sprintf("packed4x8_K=%d", K), func(b *testing.B) {
			rng := rand.New(rand.NewSource(47))
			A := simdTestRandF32(rng, 4*K)
			B := simdTestRandF32(rng, K*8)
			pb := PackMatMulB(B, K, 8)
			C := make([]float32, 4*8)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				microKernelPacked4x8(A, pb.Data, C, 0, 0, 0, K, K, 8, 8)
			}
			b.StopTimer()
			if el := b.Elapsed().Seconds(); el > 0 {
				b.ReportMetric(2*4*8*float64(K)*float64(b.N)/el/1e9, "GFLOP/s")
			}
		})
	}
}
