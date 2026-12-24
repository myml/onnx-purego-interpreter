//go:build !goexperiment.simd || !amd64

package ops

// 默认构建（非 GOEXPERIMENT=simd 或非 amd64）不启用 elementwise SIMD：
// 以下桩函数返回 false，调用方继续执行原有标量循环。

func simdLeakyReluCopyF32(src, dst []float32, alpha float32) bool { return false }
func simdReluCopyF32(src, dst []float32, workers int) bool        { return false }
func simdReluInplaceF32(data []float32, workers int) bool         { return false }
func simdLeakyReluInplaceF32(data []float32, alpha float32, workers int) bool {
	return false
}
func simdClipInplaceF32(data []float32, lo, hi float32, workers int) bool { return false }
func simdAffineInplaceF32(data []float32, scale, bias float32, workers int) bool {
	return false
}
