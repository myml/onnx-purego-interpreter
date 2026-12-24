package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// ── Xor ──

func opXor(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	a := inputs[0].(*tensor.Dense[uint8])
	b := inputs[1].(*tensor.Dense[uint8])
	ad, bd := a.Data(), b.Data()
	out := make([]uint8, len(ad))
	for i := range ad {
		if (ad[i] != 0) != (bd[i] != 0) { out[i] = 1 }
	}
	return []tensor.Tensor{tensor.NewDense[uint8](a.Shape().Clone(), out)}, nil
}

// ── BitShift ──

func opBitShift(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	direction := node.GetAttrString("direction", "LEFT")
	switch a := inputs[0].(type) {
	case *tensor.Dense[uint8]:
		b := inputs[1].(*tensor.Dense[uint8])
		ad, bd := a.Data(), b.Data()
		out := make([]uint8, len(ad))
		for i := range ad {
			if direction == "LEFT" { out[i] = ad[i] << bd[i] } else { out[i] = ad[i] >> bd[i] }
		}
		return []tensor.Tensor{tensor.NewDense[uint8](a.Shape().Clone(), out)}, nil
	default:
		return nil, fmt.Errorf("BitShift: unsupported type %T", inputs[0])
	}
}

// ── BitwiseAnd / BitwiseNot / BitwiseOr / BitwiseXor ──
// ONNX Bitwise 系列支持全部整数标量类型；运行时 tensor.Numeric 覆盖的整型均在此实现
// （f32/f64 等浮点类型保持显式错误）。

type bitwiseNumeric interface {
	~int8 | ~int16 | ~int32 | ~int64 | ~uint8 | ~uint16 | ~uint32 | ~uint64
}

func bitwiseBinaryDense[T bitwiseNumeric](a *tensor.Dense[T], bT tensor.Tensor, op func(T, T) T) ([]tensor.Tensor, error) {
	b, ok := bT.(*tensor.Dense[T])
	if !ok {
		return nil, fmt.Errorf("Bitwise: operand type mismatch %T vs %T", a, bT)
	}
	outShape, err := tensor.BroadcastShape(a.Shape(), b.Shape())
	if err != nil {
		return nil, fmt.Errorf("Bitwise: %w", err)
	}
	ad, bd := a.Data(), b.Data()
	if a.Shape().Equal(b.Shape()) {
		out := make([]T, len(ad))
		for i := range ad {
			out[i] = op(ad[i], bd[i])
		}
		return []tensor.Tensor{tensor.NewDense[T](a.Shape().Clone(), out)}, nil
	}
	// ONNX BitwiseAnd/Or/Xor 支持 multidirectional broadcasting（含标量/单维广播）。
	out := make([]T, outShape.Size())
	outStrides := tensor.Strides(outShape)
	aStrides := tensor.Strides(a.Shape())
	bStrides := tensor.Strides(b.Shape())
	for i := range out {
		ai := tensor.BroadcastIndex(i, outShape, a.Shape(), outStrides, aStrides)
		bi := tensor.BroadcastIndex(i, outShape, b.Shape(), outStrides, bStrides)
		out[i] = op(ad[ai], bd[bi])
	}
	return []tensor.Tensor{tensor.NewDense[T](outShape, out)}, nil
}

func bitwiseUnaryDense[T bitwiseNumeric](a *tensor.Dense[T], op func(T) T) []tensor.Tensor {
	ad := a.Data()
	out := make([]T, len(ad))
	for i, v := range ad {
		out[i] = op(v)
	}
	return []tensor.Tensor{tensor.NewDense[T](a.Shape().Clone(), out)}
}

func opBitwiseAnd(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	switch a := inputs[0].(type) {
	case *tensor.Dense[int8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int8) int8 { return x & y })
	case *tensor.Dense[int16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int16) int16 { return x & y })
	case *tensor.Dense[int32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int32) int32 { return x & y })
	case *tensor.Dense[int64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int64) int64 { return x & y })
	case *tensor.Dense[uint8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint8) uint8 { return x & y })
	case *tensor.Dense[uint16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint16) uint16 { return x & y })
	case *tensor.Dense[uint32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint32) uint32 { return x & y })
	case *tensor.Dense[uint64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint64) uint64 { return x & y })
	default:
		return nil, fmt.Errorf("BitwiseAnd: unsupported type %T", inputs[0])
	}
}

func opBitwiseNot(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	switch a := inputs[0].(type) {
	case *tensor.Dense[int8]:
		return bitwiseUnaryDense(a, func(x int8) int8 { return ^x }), nil
	case *tensor.Dense[int16]:
		return bitwiseUnaryDense(a, func(x int16) int16 { return ^x }), nil
	case *tensor.Dense[int32]:
		return bitwiseUnaryDense(a, func(x int32) int32 { return ^x }), nil
	case *tensor.Dense[int64]:
		return bitwiseUnaryDense(a, func(x int64) int64 { return ^x }), nil
	case *tensor.Dense[uint8]:
		return bitwiseUnaryDense(a, func(x uint8) uint8 { return ^x }), nil
	case *tensor.Dense[uint16]:
		return bitwiseUnaryDense(a, func(x uint16) uint16 { return ^x }), nil
	case *tensor.Dense[uint32]:
		return bitwiseUnaryDense(a, func(x uint32) uint32 { return ^x }), nil
	case *tensor.Dense[uint64]:
		return bitwiseUnaryDense(a, func(x uint64) uint64 { return ^x }), nil
	default:
		return nil, fmt.Errorf("BitwiseNot: unsupported type %T", inputs[0])
	}
}

func opBitwiseOr(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	switch a := inputs[0].(type) {
	case *tensor.Dense[int8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int8) int8 { return x | y })
	case *tensor.Dense[int16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int16) int16 { return x | y })
	case *tensor.Dense[int32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int32) int32 { return x | y })
	case *tensor.Dense[int64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int64) int64 { return x | y })
	case *tensor.Dense[uint8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint8) uint8 { return x | y })
	case *tensor.Dense[uint16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint16) uint16 { return x | y })
	case *tensor.Dense[uint32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint32) uint32 { return x | y })
	case *tensor.Dense[uint64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint64) uint64 { return x | y })
	default:
		return nil, fmt.Errorf("BitwiseOr: unsupported type %T", inputs[0])
	}
}

func opBitwiseXor(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	switch a := inputs[0].(type) {
	case *tensor.Dense[int8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int8) int8 { return x ^ y })
	case *tensor.Dense[int16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int16) int16 { return x ^ y })
	case *tensor.Dense[int32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int32) int32 { return x ^ y })
	case *tensor.Dense[int64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y int64) int64 { return x ^ y })
	case *tensor.Dense[uint8]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint8) uint8 { return x ^ y })
	case *tensor.Dense[uint16]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint16) uint16 { return x ^ y })
	case *tensor.Dense[uint32]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint32) uint32 { return x ^ y })
	case *tensor.Dense[uint64]:
		return bitwiseBinaryDense(a, inputs[1], func(x, y uint64) uint64 { return x ^ y })
	default:
		return nil, fmt.Errorf("BitwiseXor: unsupported type %T", inputs[0])
	}
}
