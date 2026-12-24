package ops

import (
	"math"
	"math/rand"
	"runtime"
	"testing"
)

// 本文件不依赖 GOEXPERIMENT=simd：验证 UseSIMD 开关、默认配置以及
// 关闭 SIMD 时与现有标量内核逐位一致（默认构建与 SIMD 构建都会运行）。

func simdTestRandF32(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = rng.Float32()*2 - 1
	}
	return s
}

func simdTestClone(s []float32) []float32 {
	out := make([]float32, len(s))
	copy(out, s)
	return out
}

// simdTestRefGEMM 计算 C + A*B（float64 累加），作为数值参考。
func simdTestRefGEMM(A, B, C []float32, M, N, K int) []float32 {
	out := make([]float32, M*N)
	for i := 0; i < M; i++ {
		for j := 0; j < N; j++ {
			sum := float64(C[i*N+j])
			for k := 0; k < K; k++ {
				sum += float64(A[i*K+k]) * float64(B[k*N+j])
			}
			out[i*N+j] = float32(sum)
		}
	}
	return out
}

// simdTestDiff 返回 maxAbs 与 maxRel（分母下限 1e-6，仅用于日志/粗略检查）。
func simdTestDiff(got, want []float32) (maxAbs, maxRel float64) {
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > maxAbs {
			maxAbs = d
		}
		den := math.Abs(float64(want[i]))
		if den < 1e-6 {
			den = 1e-6
		}
		if r := d / den; r > maxRel {
			maxRel = r
		}
	}
	return maxAbs, maxRel
}

func simdTestSameBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func TestSIMDConfigDefaults(t *testing.T) {
	if !DefaultKernelConfig().UseSIMD {
		t.Fatal("DefaultKernelConfig().UseSIMD 应为 true")
	}
	kcOff := DefaultKernelConfig()
	kcOff.UseSIMD = false
	if kcOff.SIMDEnabled() {
		t.Fatal("UseSIMD=false 时 SIMDEnabled() 应为 false")
	}
	// nil 接收者视为默认配置；实际是否可用由构建标签与 CPU 能力决定。
	var nilKC *KernelConfig
	if nilKC.SIMDEnabled() != simdCPUAvailable() {
		t.Fatalf("nil config SIMDEnabled=%v, simdCPUAvailable=%v", nilKC.SIMDEnabled(), simdCPUAvailable())
	}
	if DefaultKernelConfig().SIMDEnabled() != simdCPUAvailable() {
		t.Fatalf("default config SIMDEnabled=%v, simdCPUAvailable=%v",
			DefaultKernelConfig().SIMDEnabled(), simdCPUAvailable())
	}
}

func TestGEMMUseSIMDOffBitExact(t *testing.T) {
	kcOff := DefaultKernelConfig()
	kcOff.UseSIMD = false
	if kcOff.SIMDEnabled() {
		t.Fatal("UseSIMD=false 仍报告 SIMD 可用")
	}

	tiledShapes := []struct {
		name    string
		M, N, K int
	}{
		{"1x8x8", 1, 8, 8},
		{"7x13x17", 7, 13, 17},
		{"9x205x160", 9, 205, 160},
		{"37x211x160", 37, 211, 160},
		{"130x400x130", 130, 400, 130},
		{"16x200x257", 16, 200, 257},
		{"512x64x576", 512, 64, 576},
	}
	for idx, s := range tiledShapes {
		rng := rand.New(rand.NewSource(int64(1000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		bias := simdTestRandF32(rng, s.M)

		// 直通 tiled/simple：UseSIMD=false 必须与 gemmF32 逐位一致。
		want := simdTestClone(C0)
		gemmF32(A, B, want, s.M, s.N, s.K)
		got := simdTestClone(C0)
		gemmF32Auto(A, B, got, s.M, s.N, s.K, kcOff)
		if !simdTestSameBits(got, want) {
			t.Errorf("tiled %s: UseSIMD=false 与标量 gemmF32 非逐位一致", s.name)
		}

		// 列并行：同一组参数下与标量 gemmF32ParallelCols 逐位一致。
		workers := min(4, runtime.GOMAXPROCS(0))
		wantPar := simdTestClone(C0)
		gemmF32ParallelCols(A, B, wantPar, s.M, s.N, s.K, workers)
		gotPar := simdTestClone(C0)
		gemmF32ParallelColsAuto(A, B, gotPar, s.M, s.N, s.K, workers, kcOff)
		if !simdTestSameBits(gotPar, wantPar) {
			t.Errorf("tiled parallel %s: UseSIMD=false 与标量并行版非逐位一致", s.name)
		}

		// bias 版：与标量 gemmF32WithBias 逐位一致。
		wantBias := simdTestClone(C0)
		gemmF32WithBias(A, B, wantBias, s.M, s.N, s.K, bias)
		gotBias := simdTestClone(C0)
		gemmF32WithBiasAuto(A, B, gotBias, s.M, s.N, s.K, bias, kcOff)
		if !simdTestSameBits(gotBias, wantBias) {
			t.Errorf("tiled withBias %s: UseSIMD=false 与标量 withBias 非逐位一致", s.name)
		}
	}

	packedShapes := []struct {
		name    string
		M, N, K int
	}{
		{"1x8x16", 1, 8, 16},
		{"1x24x160", 1, 24, 160},
		{"3x13x20", 3, 13, 20},
		{"5x16x160", 5, 16, 160},
		{"8x16x16", 8, 16, 16},
		{"9x205x35", 9, 205, 35},
		{"9x205x160", 9, 205, 160},
		{"37x211x160", 37, 211, 160},
		{"130x400x130", 130, 400, 130},
		{"16x200x257", 16, 200, 257},
		{"64x3136x576", 64, 3136, 576},
	}
	for idx, s := range packedShapes {
		rng := rand.New(rand.NewSource(int64(2000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		pb := PackMatMulB(B, s.K, s.N)
		for _, workers := range []int{1, 4} {
			want := simdTestClone(C0)
			gemmF32PackedParallel(A, pb, want, s.M, workers)
			got := simdTestClone(C0)
			gemmF32PackedParallelAuto(A, pb, got, s.M, workers, kcOff)
			if !simdTestSameBits(got, want) {
				t.Errorf("packed %s workers=%d: UseSIMD=false 与标量 packed 非逐位一致", s.name, workers)
			}
		}
	}
}

// TestGEMMDefaultFallback 验证：在 SIMD 不可用的构建/CPU 上，默认配置
// (gemmF32Auto 等) 必须与现有标量路径逐位一致。
func TestGEMMDefaultFallback(t *testing.T) {
	kc := DefaultKernelConfig()
	if kc.SIMDEnabled() {
		t.Log("SIMD 可用：默认路径使用 SIMD，容差一致性由 SIMD 构建测试覆盖")
		return
	}
	rng := rand.New(rand.NewSource(3000))
	shapes := []struct{ M, N, K int }{{9, 205, 160}, {37, 211, 160}, {130, 400, 130}}
	for _, s := range shapes {
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		want := simdTestClone(C0)
		gemmF32(A, B, want, s.M, s.N, s.K)
		got := simdTestClone(C0)
		gemmF32Auto(A, B, got, s.M, s.N, s.K, nil)
		if !simdTestSameBits(got, want) {
			t.Fatalf("default fallback tiled %dx%dx%d 非逐位一致", s.M, s.N, s.K)
		}
	}
	for _, s := range []struct{ M, N, K int }{{1, 24, 160}, {37, 211, 160}} {
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		pb := PackMatMulB(B, s.K, s.N)
		want := simdTestClone(C0)
		gemmF32PackedParallel(A, pb, want, s.M, 4)
		got := simdTestClone(C0)
		gemmF32PackedParallelAuto(A, pb, got, s.M, 4, nil)
		if !simdTestSameBits(got, want) {
			t.Fatalf("default fallback packed %dx%dx%d 非逐位一致", s.M, s.N, s.K)
		}
	}
}
