//go:build !goexperiment.simd || !amd64

package ops

// matmulIntegerSIMUTry 默认构建（未启用 GOEXPERIMENT=simd 或非 amd64）的纯 Go 回退：
// 不启用 SIMD，由 matmulIntegerDense 走 4 行共享 B 内核（小 M 时带列切块平衡）。
func matmulIntegerSIMUTry(a, b any, out []int32, m, k, n int, aZP, bZP int32, workers int) bool {
	return false
}
