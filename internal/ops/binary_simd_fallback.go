//go:build !goexperiment.simd || !amd64

package ops

// 默认构建（非 GOEXPERIMENT=simd 或非 amd64）不启用 binary SIMD：
// 桩函数返回 false，调用方继续走原有 dispatchBinaryOp 标量实现。

func simdBinarySameShapeF32(op binaryOpKind, a, b, dst []float32, workers int) bool {
	return false
}

func simdBinaryScalarF32(op binaryOpKind, scalar float32, src, dst []float32, scalarLeft bool, workers int) bool {
	return false
}
