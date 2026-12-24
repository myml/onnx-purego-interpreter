//go:build goexperiment.simd && amd64

package ops

import "testing"

// 本文件验证 4x16 / 2x16 / 1x16 的 256-bit AVX2 微内核：
// mR×nR 块外不写、非零 i/j/k0、padding stride、K 余数，并与 float64 参考
// 以及标量 MxN 微内核对比。仅在 GOEXPERIMENT=simd && amd64 构建中编译。

func TestSIMDMicroKernels16(t *testing.T) {
	if !simdCPUAvailable() {
		t.Skip("CPU 不支持 AVX2+FMA")
	}
	scalar4x16 := func(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
		microKernelMxN(A, B, C, i, j, k0, kLen, lda, ldb, ldc, 4, 16)
	}
	scalar2x16 := func(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
		microKernelMxN(A, B, C, i, j, k0, kLen, lda, ldb, ldc, 2, 16)
	}
	scalar1x16 := func(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
		microKernelMxN(A, B, C, i, j, k0, kLen, lda, ldb, ldc, 1, 16)
	}
	for _, K := range []int{5, 8, 33, 128, 129, 257} {
		simdTestMicroKernel(t, "4x16", 4, 16, microKernel4x16SIMD, scalar4x16, K)
		simdTestMicroKernel(t, "2x16", 2, 16, microKernel2x16SIMD, scalar2x16, K)
		simdTestMicroKernel(t, "1x16", 1, 16, microKernel1x16SIMD, scalar1x16, K)
	}
}
