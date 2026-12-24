package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// Cast 宽整型目标支持（int16/uint16/uint32/uint64）及对应整型源：
//   - 整数 → 整数：按 Go/ONNX 截断回绕语义（直接类型转换）；
//   - float → 宽整型：保留既有 saturate 偏差（saturate 默认 1 时夹取到目标范围，
//     saturate=0 时直接转换）；与既有 int8/uint8/int32 的处理一致；
//   - 支持的源类型与 Bitwise 类型矩阵一致：int8/int16/int32/int64/uint8/uint16/uint32/uint64，
//     以及 float32/float64；f16/bf16 目标继续显式报错。

const castTwoPow64 = 18446744073709551616.0

func clampFloatRange(lo, hi float64) func(float64) float64 {
	return func(v float64) float64 {
		if v < lo {
			return lo
		}
		if v > hi {
			return hi
		}
		return v
	}
}

// castIntSourceTo 将整数源（含 bool 的 uint8 表示）逐元素转换为目标整型 T，返回 (数据, 是否为整数源)。
// Go 的整型转换在源值超出目标范围时按二进制补码截断回绕，符合 ONNX/ORT 的 int→int Cast。
func castIntSourceTo[T bitwiseNumeric](src tensor.Tensor) ([]T, bool) {
	switch s := src.(type) {
	case *tensor.Dense[int8]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[int16]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[int32]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[int64]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[uint8]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[uint16]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[uint32]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	case *tensor.Dense[uint64]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			out[i] = T(v)
		}
		return out, true
	}
	return nil, false
}

// castWideIntTarget 处理 uint16/int16/uint32 目标：浮点源在 saturate=true 时先夹取，
// 整数源直接回绕转换。clamp 的上下界均为可被 float64 精确表示的目标极值。
func castWideIntTarget[T bitwiseNumeric](src tensor.Tensor, saturate bool, clamp func(float64) float64) ([]T, error) {
	switch s := src.(type) {
	case *tensor.Dense[float32]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			f := float64(v)
			if saturate {
				f = clamp(f)
			}
			out[i] = T(f)
		}
		return out, nil
	case *tensor.Dense[float64]:
		d := s.Data()
		out := make([]T, len(d))
		for i, v := range d {
			if saturate {
				v = clamp(v)
			}
			out[i] = T(v)
		}
		return out, nil
	default:
		if out, ok := castIntSourceTo[T](src); ok {
			return out, nil
		}
		return nil, fmt.Errorf("Cast: unsupported source type %T", src)
	}
}

// castUint64Target 单独处理 uint64 浮点夹取：uint64 最大值无法用 float64 精确表示
// （float64(MaxUint64) 会舍入为 2^64），因此 >=2^64 时直接返回 ^uint64(0)。
func castUint64Target(src tensor.Tensor, saturate bool) ([]uint64, error) {
	switch s := src.(type) {
	case *tensor.Dense[float32]:
		d := s.Data()
		out := make([]uint64, len(d))
		for i, v := range d {
			f := float64(v)
			if saturate {
				if f < 0 {
					f = 0
				}
				if f >= castTwoPow64 {
					out[i] = ^uint64(0)
					continue
				}
			}
			out[i] = uint64(f)
		}
		return out, nil
	case *tensor.Dense[float64]:
		d := s.Data()
		out := make([]uint64, len(d))
		for i, v := range d {
			if saturate {
				if v < 0 {
					v = 0
				}
				if v >= castTwoPow64 {
					out[i] = ^uint64(0)
					continue
				}
			}
			out[i] = uint64(v)
		}
		return out, nil
	default:
		if out, ok := castIntSourceTo[uint64](src); ok {
			return out, nil
		}
		return nil, fmt.Errorf("Cast: unsupported source type %T", src)
	}
}
