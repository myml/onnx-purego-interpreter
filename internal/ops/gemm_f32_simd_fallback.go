//go:build !goexperiment.simd || !amd64

package ops

// 默认构建 / 非 amd64 平台的 fallback：与 SIMD 构建中的 Auto 入口同名，
// 始终调用现有纯 Go 标量内核，保证行为与引入 SIMD 之前逐位一致。

func gemmF32Auto(A, B, C []float32, M, N, K int, kc *KernelConfig) {
	gemmF32(A, B, C, M, N, K)
}

func gemmF32ParallelColsAuto(A, B, C []float32, M, N, K, maxWorkers int, kc *KernelConfig) {
	gemmF32ParallelCols(A, B, C, M, N, K, maxWorkers)
}

func gemmF32WithBiasAuto(A, B, C []float32, M, N, K int, bias []float32, kc *KernelConfig) {
	gemmF32WithBias(A, B, C, M, N, K, bias)
}

// conv1dF32FusedTapGemm 在默认/非 amd64 构建中不可用（调用方已用 SIMDEnabled 门控）。
func conv1dF32FusedTapGemm(
	xData, wData, biasData, outData []float32,
	N, C, L, OC, K, dilation, padLeft, outL, maxWorkers int,
) bool {
	return false
}

// conv1dF32K1TapGemm 在默认/非 amd64 构建中不可用（调用方已用 SIMDEnabled 门控）。
func conv1dF32K1TapGemm(
	xData, wData, biasData, outData []float32,
	N, C, L, OC, maxWorkers int,
) bool {
	return false
}
