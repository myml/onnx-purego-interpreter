//go:build !goexperiment.simd || !amd64

package ops

// 默认构建 / 非 amd64 平台的 fallback：始终调用现有标量 packed GEMM，
// 保证行为与引入 SIMD 之前逐位一致。

func gemmF32PackedParallelAuto(A []float32, pb *PackedB, C []float32, M, maxWorkers int, kc *KernelConfig) {
	gemmF32PackedParallel(A, pb, C, M, maxWorkers)
}
