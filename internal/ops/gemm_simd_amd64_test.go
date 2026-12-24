//go:build goexperiment.simd && amd64

package ops

import (
	"math/rand"
	"runtime"
	"testing"

	"simd/archsimd"
)

// 本文件只在 GOEXPERIMENT=simd && amd64 构建中编译：验证 AVX2(256-bit) SIMD
// 微内核与 tiled / packed GEMM 的正确性（与 float64 参考和现有标量内核对比）。
// CPU 不支持 AVX2+FMA 时全部 Skip，避免执行 SIMD 指令触发 SIGILL。

func TestSIMDFeatures(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA：SIMD 内核会自动回退标量")
	}
	t.Logf("avx=%v avx2=%v fma=%v avx512=%v avx_vnni=%v (仅使用 256-bit Float32x8，不使用 AVX-512)",
		archsimd.X86.AVX(), archsimd.X86.AVX2(), archsimd.X86.FMA(), archsimd.X86.AVX512(), archsimd.X86.AVXVNNI())
}

type simdTestMicroFn func(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int)

// simdTestMicroKernel 以带 padding 的 stride、非零 i/j/k0 与 K 余数测试
// 单个微内核：只允许写 mR×nR 块，块外必须保持不变。
func simdTestMicroKernel(t *testing.T, name string, mR, nR int, simdFn, scalarFn simdTestMicroFn, K int) {
	t.Helper()
	const i0, j0, k0 = 1, 2, 3
	kLen := K - k0
	lda, ldb, ldc := K+2, nR+5, nR+3

	rng := rand.New(rand.NewSource(int64(4000 + K)))
	A := simdTestRandF32(rng, (i0+mR)*lda)
	B := simdTestRandF32(rng, K*ldb)
	cInit := simdTestRandF32(rng, (i0+mR)*ldc)

	ref := simdTestClone(cInit)
	for r := 0; r < mR; r++ {
		for c := 0; c < nR; c++ {
			idx := (i0+r)*ldc + j0 + c
			sum := float64(cInit[idx])
			for kk := 0; kk < kLen; kk++ {
				sum += float64(A[(i0+r)*lda+k0+kk]) * float64(B[(k0+kk)*ldb+j0+c])
			}
			ref[idx] = float32(sum)
		}
	}

	got := simdTestClone(cInit)
	simdFn(A, B, got, i0, j0, k0, kLen, lda, ldb, ldc)
	sc := simdTestClone(cInit)
	scalarFn(A, B, sc, i0, j0, k0, kLen, lda, ldb, ldc)

	refAbs, refRel := simdTestDiff(got, ref)
	scAbs, _ := simdTestDiff(sc, ref)
	vsAbs, _ := simdTestDiff(got, sc)
	t.Logf("%s K=%d: simd-vs-f64 maxAbs=%.3g maxRel=%.3g | scalar-vs-f64 maxAbs=%.3g | simd-vs-scalar maxAbs=%.3g",
		name, K, refAbs, refRel, scAbs, vsAbs)
	if refAbs > 1e-3 {
		t.Errorf("%s K=%d: SIMD 对 float64 参考 maxAbs=%.3g > 1e-3", name, K, refAbs)
	}
	for idx := range cInit {
		r, c := idx/ldc, idx%ldc
		inBlock := r >= i0 && r < i0+mR && c >= j0 && c < j0+nR
		if !inBlock && !simdTestSameBits(got[idx:idx+1], cInit[idx:idx+1]) {
			t.Errorf("%s K=%d: 写出了 mR×nR 块之外 (row=%d col=%d)", name, K, r, c)
		}
	}
}

func TestSIMDMicroKernels(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	for _, K := range []int{5, 8, 33, 128, 129, 257} {
		simdTestMicroKernel(t, "4x8", 4, 8, microKernel4x8SIMD, microKernel4x8, K)
		simdTestMicroKernel(t, "2x8", 2, 8, microKernel2x8SIMD, microKernel2x8, K)
		simdTestMicroKernel(t, "1x8", 1, 8, microKernel1x8SIMD, microKernel1x8, K)
	}
}

// TestSIMDPackedMicroKernel4x8 验证 packed B 面板布局、k 面板偏移与 j 面板尾
// 下 4x8 微内核的索引正确性（jLen>=8 的 panel；jLen<8 走标量路径）。
func TestSIMDPackedMicroKernel4x8(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	shapes := []struct{ K, N int }{{16, 8}, {37, 16}, {160, 24}, {257, 40}}
	for si, sh := range shapes {
		rng := rand.New(rand.NewSource(int64(5000 + si)))
		A := simdTestRandF32(rng, 4*sh.K)
		B := simdTestRandF32(rng, sh.K*sh.N)
		cInit := simdTestRandF32(rng, 4*sh.N)
		pb := PackMatMulB(B, sh.K, sh.N)
		kPanels := (sh.K + kc - 1) / kc

		for jp := 0; jp < (sh.N+nr-1)/nr; jp++ {
			j0 := jp * nr
			jLen := min(nr, sh.N-j0)
			if jLen < 8 {
				continue // 标量列尾路径不在本测试范围
			}
			for k0 := 0; k0 < sh.K; k0 += kc {
				kEnd := min(k0+kc, sh.K)
				kLen := kEnd - k0
				panelOff := jp*kPanels*kc*nr + (k0/kc)*kc*nr

				ref := simdTestClone(cInit)
				for r := 0; r < 4; r++ {
					for c := 0; c < 8; c++ {
						idx := r*sh.N + j0 + c
						sum := float64(cInit[idx])
						for kk := 0; kk < kLen; kk++ {
							sum += float64(A[r*sh.K+k0+kk]) * float64(B[(k0+kk)*sh.N+j0+c])
						}
						ref[idx] = float32(sum)
					}
				}
				got := simdTestClone(cInit)
				microKernelPacked4x8SIMD(A, pb.Data[panelOff:], got, 0, j0, k0, kLen, sh.K, sh.N)
				sc := simdTestClone(cInit)
				microKernelPacked4x8(A, pb.Data[panelOff:], sc, 0, j0, k0, kLen, sh.K, sh.N, jLen)

				refAbs, _ := simdTestDiff(got, ref)
				vsAbs, _ := simdTestDiff(got, sc)
				t.Logf("packed4x8 K=%d N=%d j0=%d k0=%d: simd-vs-f64 maxAbs=%.3g simd-vs-scalar maxAbs=%.3g",
					sh.K, sh.N, j0, k0, refAbs, vsAbs)
				if refAbs > 1e-3 {
					t.Errorf("packed4x8 K=%d N=%d j0=%d k0=%d maxAbs=%.3g", sh.K, sh.N, j0, k0, refAbs)
				}
				// 块外（列 j0..j0+7 之外、行 0..3 之外）不得被修改。
				for r := 0; r < 4; r++ {
					for c := 0; c < sh.N; c++ {
						if c >= j0 && c < j0+8 {
							continue
						}
						idx := r*sh.N + c
						if !simdTestSameBits(got[idx:idx+1], cInit[idx:idx+1]) {
							t.Errorf("packed4x8 K=%d N=%d j0=%d: 写出块外 row=%d col=%d", sh.K, sh.N, j0, r, c)
						}
					}
				}
			}
		}
	}
}

// TestSIMDGEMMParity 在边界形状（M/N/K 余数、j/k/mc 面板边界、packed/非 packed）
// 上比较 SIMD、标量、float64 参考与自动入口。容差 2e-4 覆盖 K<=576、|x|<=1 时
// FMA/累加顺序重排的 float32 误差；实测约 1e-6~1e-5。
func TestSIMDGEMMParity(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	kc := DefaultKernelConfig()
	if !kc.SIMDEnabled() {
		t.Fatal("SIMD 可用但默认配置 SIMDEnabled=false")
	}
	shapes := []struct {
		name    string
		M, N, K int
	}{
		// simple 路径（M*K+K*N <= 32Ki）
		{"simple_1x8x8", 1, 8, 8},
		{"simple_4x16x32", 4, 16, 32},
		{"simple_7x13x17", 7, 13, 17},
		// tiled 路径：M/N/K 余数、打包面板边界
		{"tiled_8x205x160", 8, 205, 160},
		{"tiled_9x205x160", 9, 205, 160},
		{"tiled_37x211x129", 37, 211, 129},
		{"tiled_37x211x160", 37, 211, 160},
		{"tiled_130x400x130", 130, 400, 130},
		{"tiled_16x200x257", 16, 200, 257},
		{"tiled_512x64x576", 512, 64, 576},
		{"tiled_64x3136x576", 64, 3136, 576},
	}
	for idx, s := range shapes {
		rng := rand.New(rand.NewSource(int64(6000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)

		ref := simdTestRefGEMM(A, B, C0, s.M, s.N, s.K)

		sc := simdTestClone(C0)
		gemmF32(A, B, sc, s.M, s.N, s.K)
		simd := simdTestClone(C0)
		gemmF32SIMD(A, B, simd, s.M, s.N, s.K)
		auto := simdTestClone(C0)
		gemmF32Auto(A, B, auto, s.M, s.N, s.K, kc)

		simdRefAbs, simdRefRel := simdTestDiff(simd, ref)
		scRefAbs, scRefRel := simdTestDiff(sc, ref)
		autoScAbs, _ := simdTestDiff(auto, sc)
		if !simdTestSameBits(auto, simd) {
			t.Errorf("%s: gemmF32Auto 与 gemmF32SIMD 非逐位一致", s.name)
		}
		t.Logf("%s: simd-vs-f64 maxAbs=%.3g maxRel=%.3g | scalar-vs-f64 maxAbs=%.3g maxRel=%.3g | simd-vs-scalar(poss.) maxAbs=%.3g",
			s.name, simdRefAbs, simdRefRel, scRefAbs, scRefRel, autoScAbs)
		if simdRefAbs > 2e-4 {
			t.Errorf("%s: SIMD 对 float64 参考 maxAbs=%.3g > 2e-4", s.name, simdRefAbs)
		}
		if autoScAbs > 2e-4 {
			t.Errorf("%s: SIMD 与标量 maxAbs=%.3g > 2e-4", s.name, autoScAbs)
		}
	}
}

// TestSIMDGEMMParallelColsParity 验证列条带并行 SIMD 路径与参考一致，
// 且与标量并行版在容差内一致。
func TestSIMDGEMMParallelColsParity(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	kc := DefaultKernelConfig()
	if !kc.SIMDEnabled() {
		t.Fatal("SIMD 可用但默认配置 SIMDEnabled=false")
	}
	workers := min(4, runtime.GOMAXPROCS(0))
	if workers < 2 {
		workers = 2 // 即使 GOMAXPROCS=1 也覆盖 goroutine 分派路径
	}
	shapes := []struct {
		name    string
		M, N, K int
	}{
		{"9x205x160", 9, 205, 160},
		{"37x211x160", 37, 211, 160},
		{"130x400x130", 130, 400, 130},
	}
	for idx, s := range shapes {
		rng := rand.New(rand.NewSource(int64(7000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		ref := simdTestRefGEMM(A, B, C0, s.M, s.N, s.K)

		sc := simdTestClone(C0)
		gemmF32ParallelCols(A, B, sc, s.M, s.N, s.K, workers)
		simd := simdTestClone(C0)
		gemmF32ParallelColsSIMD(A, B, simd, s.M, s.N, s.K, workers)
		auto := simdTestClone(C0)
		gemmF32ParallelColsAuto(A, B, auto, s.M, s.N, s.K, workers, kc)

		simdRefAbs, _ := simdTestDiff(simd, ref)
		scRefAbs, _ := simdTestDiff(sc, ref)
		vsAbs, _ := simdTestDiff(simd, sc)
		if !simdTestSameBits(auto, simd) {
			t.Errorf("%s: ParallelColsAuto 与 ParallelColsSIMD 非逐位一致", s.name)
		}
		t.Logf("cols %s workers=%d: simd-vs-f64 maxAbs=%.3g | scalar-vs-f64 maxAbs=%.3g | simd-vs-scalar maxAbs=%.3g",
			s.name, workers, simdRefAbs, scRefAbs, vsAbs)
		if simdRefAbs > 2e-4 {
			t.Errorf("%s: 并行 SIMD 对 float64 参考 maxAbs=%.3g > 2e-4", s.name, simdRefAbs)
		}
	}
}

func TestSIMDWithBiasParity(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	kc := DefaultKernelConfig()
	shapes := []struct {
		name    string
		M, N, K int
	}{
		{"9x205x160", 9, 205, 160},
		{"37x211x160", 37, 211, 160},
	}
	for idx, s := range shapes {
		rng := rand.New(rand.NewSource(int64(8000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		bias := simdTestRandF32(rng, s.M)
		C0 := simdTestRandF32(rng, s.M*s.N)
		// gemmF32WithBias 的语义是先 GEMM(C0+A*B) 再加 bias，因此参考为
		// refGEMM(C0) + bias。
		refBase := simdTestRefGEMM(A, B, C0, s.M, s.N, s.K)
		ref := make([]float32, len(refBase))
		for i := range refBase {
			ref[i] = refBase[i] + bias[i/s.N]
		}

		sc := simdTestClone(C0)
		gemmF32WithBias(A, B, sc, s.M, s.N, s.K, bias)
		simd := simdTestClone(C0)
		gemmF32WithBiasSIMD(A, B, simd, s.M, s.N, s.K, bias)
		auto := simdTestClone(C0)
		gemmF32WithBiasAuto(A, B, auto, s.M, s.N, s.K, bias, kc)

		simdRefAbs, _ := simdTestDiff(simd, ref)
		scRefAbs, _ := simdTestDiff(sc, ref)
		vsAbs, _ := simdTestDiff(simd, sc)
		if !simdTestSameBits(auto, simd) {
			t.Errorf("%s: WithBiasAuto 与 WithBiasSIMD 非逐位一致", s.name)
		}
		t.Logf("bias %s: simd-vs-f64 maxAbs=%.3g | scalar-vs-f64 maxAbs=%.3g | simd-vs-scalar maxAbs=%.3g",
			s.name, simdRefAbs, scRefAbs, vsAbs)
		if simdRefAbs > 2e-4 {
			t.Errorf("%s: withBias SIMD 对 float64 参考 maxAbs=%.3g > 2e-4", s.name, simdRefAbs)
		}
	}
}

// TestSIMDPackedParity 覆盖 packed 权重 GEMM 的 4x8/2x8/1x8、jLen<8 列尾、
// k 面板(kc=128)、M=1..5 串行 decode 与 M>=8 行并行路径。
func TestSIMDPackedParity(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	kc := DefaultKernelConfig()
	if !kc.SIMDEnabled() {
		t.Fatal("SIMD 可用但默认配置 SIMDEnabled=false")
	}
	shapes := []struct {
		name    string
		M, N, K int
	}{
		{"1x8x16", 1, 8, 16},
		{"1x24x160", 1, 24, 160},
		{"2x24x160", 2, 24, 160},
		{"3x24x160", 3, 24, 160},
		{"4x24x160", 4, 24, 160},
		{"5x16x160", 5, 16, 160},
		{"8x16x16", 8, 16, 16},
		{"9x205x35", 9, 205, 35},
		{"9x205x160", 9, 205, 160},
		{"37x211x160", 37, 211, 160},
		{"130x400x130", 130, 400, 130},
		{"16x200x257", 16, 200, 257},
		{"64x3136x576", 64, 3136, 576},
	}
	for idx, s := range shapes {
		rng := rand.New(rand.NewSource(int64(9000 + idx)))
		A := simdTestRandF32(rng, s.M*s.K)
		B := simdTestRandF32(rng, s.K*s.N)
		C0 := simdTestRandF32(rng, s.M*s.N)
		pb := PackMatMulB(B, s.K, s.N)
		ref := simdTestRefGEMM(A, B, C0, s.M, s.N, s.K)

		for _, workers := range []int{1, 4} {
			sc := simdTestClone(C0)
			gemmF32PackedParallel(A, pb, sc, s.M, workers)
			simd := simdTestClone(C0)
			gemmF32PackedParallelSIMD(A, pb, simd, s.M, workers)
			auto := simdTestClone(C0)
			gemmF32PackedParallelAuto(A, pb, auto, s.M, workers, kc)

			simdRefAbs, simdRefRel := simdTestDiff(simd, ref)
			scRefAbs, _ := simdTestDiff(sc, ref)
			vsAbs, _ := simdTestDiff(simd, sc)
			if !simdTestSameBits(auto, simd) {
				t.Errorf("packed %s workers=%d: Auto 与 SIMD 非逐位一致", s.name, workers)
			}
			t.Logf("packed %s workers=%d: simd-vs-f64 maxAbs=%.3g maxRel=%.3g | scalar-vs-f64 maxAbs=%.3g | simd-vs-scalar maxAbs=%.3g",
				s.name, workers, simdRefAbs, simdRefRel, scRefAbs, vsAbs)
			if simdRefAbs > 2e-4 {
				t.Errorf("packed %s workers=%d: SIMD 对 float64 参考 maxAbs=%.3g > 2e-4", s.name, workers, simdRefAbs)
			}
			if vsAbs > 2e-4 {
				t.Errorf("packed %s workers=%d: SIMD 与标量 maxAbs=%.3g > 2e-4", s.name, workers, vsAbs)
			}
		}
	}
}
