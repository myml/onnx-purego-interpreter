package ops

import "github.com/Kazuhito00/onnx-purego-interpreter/tensor"

// allocData 为算子输出分配底层数据。float32 走运行期缓冲区池，其它类型仍走
// 普通 make；zero 表示调用方需要零初始化（例如依赖零值的 reducer/Relu）。
func allocData[T tensor.Numeric](n int, zero bool) ([]T, bool) {
	var zeroT T
	if _, ok := any(zeroT).(float32); ok {
		var b []float32
		if zero {
			b = tensor.GetFloat32(n)
		} else {
			b = tensor.GetFloat32Uninitialized(n)
		}
		return any(b).([]T), true
	}
	return make([]T, n), false
}

// wrapDense 用 allocData 返回的数据构造张量；池化的 float32 数据标记为 poolable，
// 由 lowering 在最后使用点归还（有别名时 runtime 会先取消池化）。
func wrapDense[T tensor.Numeric](shape tensor.Shape, data []T, pooled bool) *tensor.Dense[T] {
	if pooled {
		if b, ok := any(data).([]float32); ok {
			return any(tensor.NewDenseFloat32Pooled(shape, b)).(*tensor.Dense[T])
		}
	}
	return tensor.NewDense[T](shape, data)
}
