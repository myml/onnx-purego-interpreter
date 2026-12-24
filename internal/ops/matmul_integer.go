package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// opMatMulInteger 实现 ONNX MatMulInteger（opset 10+）。
// 输入为 uint8/int8，先减去可选的逐张量零点，再做矩阵乘法，输出 int32。
// 当前实现覆盖目标 SenseVoice INT8 模型所需的“N-D A × 2D B + 标量零点”形式；
// 更一般的 N-D B 广播和逐通道零点在后续 opset 完整性工作中补齐。
func opMatMulInteger(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return nil, fmt.Errorf("MatMulInteger: expects at least A and B")
	}
	aZP, err := matmulIntegerZeroPoint(inputs, 2, "A")
	if err != nil {
		return nil, err
	}
	bZP, err := matmulIntegerZeroPoint(inputs, 3, "B")
	if err != nil {
		return nil, err
	}

	switch a := inputs[0].(type) {
	case *tensor.Dense[uint8]:
		b, ok := inputs[1].(*tensor.Dense[uint8])
		if !ok {
			return nil, fmt.Errorf("MatMulInteger: mixed input types %T and %T", inputs[0], inputs[1])
		}
		return matmulIntegerDense(a, b, aZP, bZP)
	case *tensor.Dense[int8]:
		b, ok := inputs[1].(*tensor.Dense[int8])
		if !ok {
			return nil, fmt.Errorf("MatMulInteger: mixed input types %T and %T", inputs[0], inputs[1])
		}
		return matmulIntegerDense(a, b, aZP, bZP)
	default:
		return nil, fmt.Errorf("MatMulInteger: unsupported input type %T", inputs[0])
	}
}

// matmulIntegerZeroPoint 读取第 idx 个输入中的可选零点。
// 目标模型使用标量零点；非标量零点以后可扩展为逐行/逐列语义。
func matmulIntegerZeroPoint(inputs []tensor.Tensor, idx int, name string) (int64, error) {
	if len(inputs) <= idx || inputs[idx] == nil {
		return 0, nil
	}
	switch z := inputs[idx].(type) {
	case *tensor.Dense[uint8]:
		if z.Len() != 1 {
			return 0, fmt.Errorf("MatMulInteger: %s zero point must be scalar, got %v", name, z.Shape())
		}
		return int64(z.Data()[0]), nil
	case *tensor.Dense[int8]:
		if z.Len() != 1 {
			return 0, fmt.Errorf("MatMulInteger: %s zero point must be scalar, got %v", name, z.Shape())
		}
		return int64(z.Data()[0]), nil
	default:
		return 0, fmt.Errorf("MatMulInteger: unsupported %s zero point type %T", name, inputs[idx])
	}
}

// matmulIntegerDense 执行整数矩阵乘法：A 的最后两维/更多维与 2-D B 相乘。
// A 形状为 [..., M, K]，B 形状为 [K, N]，输出形状为 [..., M, N]，类型 int32。
func matmulIntegerDense[T ~uint8 | ~int8](a, b *tensor.Dense[T], aZP, bZP int64) ([]tensor.Tensor, error) {
	as, bs := a.Shape(), b.Shape()
	if as.NDim() < 2 {
		return nil, fmt.Errorf("MatMulInteger: A must have rank >= 2, got %v", as)
	}
	if bs.NDim() != 2 {
		return nil, fmt.Errorf("MatMulInteger: B must be 2-D in current implementation, got %v", bs)
	}
	k := as[as.NDim()-1]
	n := bs[1]
	if bs[0] != k {
		return nil, fmt.Errorf("MatMulInteger: inner dimension mismatch: A %v vs B %v", as, bs)
	}
	m := 1
	for _, d := range as[:as.NDim()-1] {
		m *= d
	}
	if k < 0 || n < 0 || m < 0 {
		return nil, fmt.Errorf("MatMulInteger: invalid shapes A=%v B=%v", as, bs)
	}

	// 输出形状 = A 去掉最后一维，再拼接 B 的最后一维。
	outShape := make(tensor.Shape, len(as))
	copy(outShape, as)
	outShape[len(outShape)-1] = n

	out := make([]int32, m*n)
	ad, bd := a.Data(), b.Data()
	for row := 0; row < m; row++ {
		outRow := out[row*n : (row+1)*n]
		aRow := ad[row*k : (row+1)*k]
		for kk := 0; kk < k; kk++ {
			av := int64(aRow[kk]) - aZP
			if av == 0 {
				continue
			}
			bRow := bd[kk*n : (kk+1)*n]
			for col := 0; col < n; col++ {
				outRow[col] += int32(av * (int64(bRow[col]) - bZP))
			}
		}
	}
	return []tensor.Tensor{tensor.NewDense[int32](outShape, out)}, nil
}
