package ops

import "github.com/Kazuhito00/onnx-purego-interpreter/tensor"

// binaryOpKind 标识 Add/Sub/Mul/Div，用于把 float32 同形状/标量广播
// 快速路径交给 SIMD 实现；不改变其它算子或通用广播路径。
type binaryOpKind uint8

const (
	binaryAdd binaryOpKind = iota
	binarySub
	binaryMul
	binaryDiv
)

// binaryOpF32Fast 尝试对 float32 的 Add/Sub/Mul/Div 使用 SIMD 快速路径：
// 仅处理同形状、右标量、左标量三种最常见情形；其它广播或类型返回 false，
// 调用方继续使用原有 dispatchBinaryOp/binaryOp 通用实现。
// 仅在 activeActConfig.SIMDEnabled()（UseSIMD 开启、SIMD 构建且 CPU 支持
// AVX2+FMA）时执行；UseSIMD=false 或默认构建回退原标量路径。
func binaryOpF32Fast(inputs []tensor.Tensor, op binaryOpKind) (tensor.Tensor, bool) {
	if len(inputs) != 2 {
		return nil, false
	}
	a, ok := inputs[0].(*tensor.Dense[float32])
	if !ok {
		return nil, false
	}
	b, ok := inputs[1].(*tensor.Dense[float32])
	if !ok {
		return nil, false
	}
	if activeActConfig == nil || !activeActConfig.SIMDEnabled() {
		return nil, false
	}
	outShape, err := tensor.BroadcastShape(a.Shape(), b.Shape())
	if err != nil {
		// 形状不兼容：交回通用实现返回一致的错误。
		return nil, false
	}
	ad, bd := a.Data(), b.Data()

	var (
		n   int
		dst []float32
		run bool
	)
	switch {
	case a.Shape().Equal(b.Shape()):
		n = a.Len()
		dst = tensor.GetFloat32Uninitialized(n)
		workers := 1
		if n >= elementwiseParallelMin {
			workers = activeActConfig.ParallelOpsWorkers()
		}
		run = simdBinarySameShapeF32(op, ad, bd, dst, workers)
	case b.Len() == 1:
		n = a.Len()
		dst = tensor.GetFloat32Uninitialized(n)
		workers := 1
		if n >= elementwiseParallelMin {
			workers = activeActConfig.ParallelOpsWorkers()
		}
		run = simdBinaryScalarF32(op, bd[0], ad, dst, false, workers)
	case a.Len() == 1:
		n = b.Len()
		dst = tensor.GetFloat32Uninitialized(n)
		workers := 1
		if n >= elementwiseParallelMin {
			workers = activeActConfig.ParallelOpsWorkers()
		}
		run = simdBinaryScalarF32(op, ad[0], bd, dst, true, workers)
	default:
		return nil, false
	}
	if !run {
		tensor.PutFloat32(dst)
		return nil, false
	}
	return tensor.NewDenseFloat32Pooled(outShape, dst), true
}
