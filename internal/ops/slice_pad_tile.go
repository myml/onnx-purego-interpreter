package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// padParallelMin 是 Pad 输出元素数达到该阈值时启用并行填充的最小规模；
// 并行度遵循 activeActConfig.ParallelOpsWorkers()（nil 时为 GOMAXPROCS）；
// 输出元素区间互不重叠，结果逐位确定；小张量保持串行以避免 goroutine 开销。
var padParallelMin = 2048

// Slice
func opSlice(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	data := inputs[0]

	// opset >= 10: starts/ends/axes/steps from inputs[1..4]
	// opset <= 9: starts/ends/axes from attributes
	var starts, ends, axes, steps []int64
	if len(inputs) > 1 && inputs[1] != nil {
		starts = toInt64Slice(inputs[1])
		ends = toInt64Slice(inputs[2])
		if len(inputs) > 3 && inputs[3] != nil {
			axes = toInt64Slice(inputs[3])
		}
		if len(inputs) > 4 && inputs[4] != nil {
			steps = toInt64Slice(inputs[4])
		}
	} else {
		starts = node.GetAttrInts("starts", nil)
		ends = node.GetAttrInts("ends", nil)
		axes = node.GetAttrInts("axes", nil)
	}

	shape := data.Shape()
	ndim := shape.NDim()

	if axes == nil {
		axes = make([]int64, len(starts))
		for i := range axes {
			axes[i] = int64(i)
		}
	}
	if steps == nil {
		steps = make([]int64, len(starts))
		for i := range steps {
			steps[i] = 1
		}
	}

	// Normalize and compute output shape
	outShape := shape.Clone()
	sliceParams := make([]struct{ start, end, step int }, ndim)
	for d := 0; d < ndim; d++ {
		sliceParams[d] = struct{ start, end, step int }{0, shape[d], 1}
	}
	for i, ax := range axes {
		d := int(ax)
		if d < 0 {
			d += ndim
		}
		rawStart := starts[i]
		rawEnd := ends[i]
		s := int(rawStart)
		e := int(rawEnd)
		st := int(steps[i])
		dim := shape[d]
		if st == 0 {
			st = 1
		}
		if st > 0 {
			if s < 0 {
				s += dim
			}
			if e < 0 {
				e += dim
			}
			if rawEnd > 2000000000 {
				e = dim
			}
			if s < 0 {
				s = 0
			}
			if s > dim {
				s = dim
			}
			if e < 0 {
				e = 0
			}
			if e > dim {
				e = dim
			}
		} else {
			if rawStart < 0 {
				s += dim
			}
			if rawEnd < 0 {
				e += dim
			}
			if rawEnd < -2000000000 {
				e = -1
			}
			if s < 0 {
				s = dim - 1
			}
			if s >= dim {
				s = dim - 1
			}
			if e < -1 {
				e = -1
			}
			if e >= dim {
				e = dim - 1
			}
		}
		n := 0
		if st > 0 {
			for idx := s; idx < e; idx += st {
				n++
			}
		} else {
			for idx := s; idx > e; idx += st {
				n++
			}
		}
		outShape[d] = n
		sliceParams[d] = struct{ start, end, step int }{s, e, st}
	}

	switch dt := data.(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	case *tensor.Dense[float64]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	case *tensor.Dense[int64]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	case *tensor.Dense[int32]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	case *tensor.Dense[uint8]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	case *tensor.Dense[int8]:
		return []tensor.Tensor{sliceDense(dt, outShape, sliceParams)}, nil
	default:
		return nil, fmt.Errorf("Slice: unsupported type %T", data)
	}
}

func sliceDense[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, params []struct{ start, end, step int }) *tensor.Dense[T] {
	src := t.Data()
	srcShape := t.Shape()
	ndim := srcShape.NDim()
	size := outShape.Size()
	out := make([]T, size)
	if size == 0 || ndim == 0 {
		return tensor.NewDense[T](outShape, out)
	}
	srcStrides := tensor.Strides(srcShape)

	// 最内次元は src 上で等間隔(step==1 なら連続)なのでラン単位で書く。
	// 外側座標はカウンタの差分更新で回し、毎要素の除算を排除する。
	innerN := outShape[ndim-1]
	innerStep := params[ndim-1].step * srcStrides[ndim-1]
	outer := size / innerN
	outerStrides := make([]int, ndim-1)
	os := 1
	for d := ndim - 2; d >= 0; d-- {
		outerStrides[d] = os
		os *= outShape[d]
	}
	base0 := 0
	for d := 0; d < ndim; d++ {
		base0 += params[d].start * srcStrides[d]
	}

	workers := 1
	if size >= elementwiseParallelMin && outer > 1 {
		workers = activeActConfig.ParallelOpsWorkers()
	}
	forEachRangeParallel(outer, workers, func(lo, hi int) {
		coords := make([]int, ndim-1)
		srcBase := base0
		rem := lo
		for d := 0; d < ndim-1; d++ {
			c := rem / outerStrides[d]
			rem %= outerStrides[d]
			coords[d] = c
			srcBase += c * params[d].step * srcStrides[d]
		}
		for o := lo; o < hi; o++ {
			dstOff := o * innerN
			if innerStep == 1 {
				copy(out[dstOff:dstOff+innerN], src[srcBase:srcBase+innerN])
			} else {
				s := srcBase
				row := out[dstOff : dstOff+innerN : dstOff+innerN]
				for k := range row {
					row[k] = src[s]
					s += innerStep
				}
			}
			for d := ndim - 2; d >= 0; d-- {
				coords[d]++
				srcBase += params[d].step * srcStrides[d]
				if coords[d] < outShape[d] {
					break
				}
				srcBase -= coords[d] * params[d].step * srcStrides[d]
				coords[d] = 0
			}
		}
	})
	return tensor.NewDense[T](outShape, out)
}

// Pad
func opPad(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) == 0 || inputs[0] == nil {
		return nil, fmt.Errorf("Pad: no input")
	}
	var padsData []int64
	var constVal float32 // opset<=10 的 value 属性（float）回退
	var constAny any     // opset>=11 的 constant_value 输入（保持源类型/精度）
	ndim := inputs[0].Shape().NDim()

	// opset >= 11: pads from input[1]
	padsProvided := false
	if len(inputs) > 1 && inputs[1] != nil {
		if pt, ok := inputs[1].(*tensor.Dense[int64]); ok {
			padsData = pt.Data()
			padsProvided = true
		}
	}
	// opset <= 10: pads from attribute
	if !padsProvided {
		padsData = node.GetAttrInts("pads", nil)
	}
	if padsData == nil && !padsProvided {
		return nil, fmt.Errorf("Pad: no pads provided")
	}

	// Pad-18 的 axes 输入（optional 第 4 输入）：把部分轴的 pads 映射为完整的
	// 2*ndim 数组。旧版本（<18）忽略该输入，保持旧语义；未知版本（<=0）按存在处理。
	axesProvided := false
	var axesData []int64
	if len(inputs) > 3 && inputs[3] != nil && (node.OpsetVersion <= 0 || node.OpsetVersion >= 18) {
		at, ok := inputs[3].(*tensor.Dense[int64])
		if !ok {
			return nil, fmt.Errorf("Pad: axes input must be int64, got %T", inputs[3])
		}
		axesData = at.Data()
		axesProvided = true
	}
	if axesProvided {
		numAxes := len(axesData)
		if len(padsData) != 2*numAxes {
			return nil, fmt.Errorf("Pad: pads length %d does not match 2*len(axes)=%d", len(padsData), 2*numAxes)
		}
		fullPads := make([]int64, 2*ndim)
		seen := make([]bool, ndim)
		for i, rawAxis := range axesData {
			ax := int(rawAxis)
			if ax < 0 {
				ax += ndim
			}
			if ax < 0 || ax >= ndim {
				return nil, fmt.Errorf("Pad: axes[%d]=%d out of range for rank %d", i, rawAxis, ndim)
			}
			if seen[ax] {
				return nil, fmt.Errorf("Pad: duplicate axis %d in axes", ax)
			}
			seen[ax] = true
			fullPads[ax] = padsData[i]
			fullPads[ndim+ax] = padsData[numAxes+i]
		}
		padsData = fullPads
	} else {
		padsData = normalizePads(padsData, ndim)
	}

	// constant value from input[2] (opset >= 11) or attribute (opset <= 10)。
	// 保留 constant_value 的原始类型与精度（int64 大值不能先经过 float32）。
	if len(inputs) > 2 && inputs[2] != nil {
		switch cv := inputs[2].(type) {
		case *tensor.Dense[float32]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		case *tensor.Dense[float64]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		case *tensor.Dense[int32]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		case *tensor.Dense[int64]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		case *tensor.Dense[uint8]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		case *tensor.Dense[int8]:
			if cv.Len() > 0 {
				constAny = cv.At(0)
			}
		default:
			return nil, fmt.Errorf("Pad: unsupported constant_value type %T", inputs[2])
		}
	} else {
		constVal = node.GetAttrFloat("value", 0)
	}

	mode := node.GetAttrString("mode", "constant")

	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[float32](constAny, float64(constVal)), mode)}, nil
	case *tensor.Dense[float64]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[float64](constAny, float64(constVal)), mode)}, nil
	case *tensor.Dense[int32]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[int32](constAny, float64(constVal)), mode)}, nil
	case *tensor.Dense[int64]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[int64](constAny, float64(constVal)), mode)}, nil
	case *tensor.Dense[uint8]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[uint8](constAny, float64(constVal)), mode)}, nil
	case *tensor.Dense[int8]:
		return []tensor.Tensor{padDenseWithMode(dt, padsData, padConstAs[int8](constAny, float64(constVal)), mode)}, nil
	default:
		return nil, fmt.Errorf("Pad: unsupported type %T", inputs[0])
	}
}

// padConstAs 把 constant_value 输入（或旧版 value 属性回退）转换为目标 dtype；
// 支持 f32/f64/int32/int64/uint8/int8 并保持整型大值与浮点精度。
func padConstAs[T tensor.Numeric](v any, fallback float64) T {
	switch x := v.(type) {
	case nil:
		return T(fallback)
	case float32:
		return T(x)
	case float64:
		return T(x)
	case int32:
		return T(x)
	case int64:
		return T(x)
	case uint8:
		return T(x)
	case int8:
		return T(x)
	default:
		return T(fallback)
	}
}

func padDenseWithMode[T tensor.Numeric](t *tensor.Dense[T], pads []int64, constVal T, mode string) *tensor.Dense[T] {
	shape := t.Shape()
	ndim := shape.NDim()
	pads = normalizePads(pads, ndim)
	outShape := make(tensor.Shape, ndim)
	// 逐维拆分正 padding 与负 padding（负值表示裁剪）。ONNX Pad（opset 11+）允许
	// 负 pads；用输出坐标映射到裁剪后的源坐标，避免负下标。
	type dimMap struct {
		padBegin int // 正的开头 padding
		cropLen  int // 裁剪后的有效长度
		cropAt   int // 裁剪后在原维度中的起始坐标
	}
	maps := make([]dimMap, ndim)
	for d := 0; d < ndim; d++ {
		begin := int(pads[d])
		endPad := int(pads[ndim+d])
		cropAt := 0
		if begin < 0 {
			cropAt = -begin
		}
		cropEnd := shape[d]
		if endPad < 0 {
			cropEnd += endPad
		}
		cropLen := cropEnd - cropAt
		if cropLen < 0 {
			cropLen = 0
		}
		padBegin := 0
		if begin > 0 {
			padBegin = begin
		}
		padEnd := 0
		if endPad > 0 {
			padEnd = endPad
		}
		outShape[d] = padBegin + cropLen + padEnd
		maps[d] = dimMap{padBegin: padBegin, cropLen: cropLen, cropAt: cropAt}
	}
	out, pooledOut := allocData[T](outShape.Size(), true)
	isConstant := mode != "reflect" && mode != "edge"
	workers := 1
	if len(out) >= padParallelMin {
		workers = activeActConfig.ParallelOpsWorkers()
	}
	// 常数填充模式下先填常数；其它模式默认 0，有效位置再覆盖。
	if isConstant && constVal != 0 {
		forEachRangeParallel(len(out), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				out[i] = constVal
			}
		})
	}
	src := t.Data()
	srcStrides := tensor.Strides(shape)
	outStrides := tensor.Strides(outShape)
	forEachRangeParallel(len(out), workers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			rem := i
			srcIdx := 0
			valid := true
			for d := 0; d < ndim; d++ {
				outCoord := rem / outStrides[d]
				rem %= outStrides[d]
				m := &maps[d]
				q := outCoord - m.padBegin
				switch mode {
				case "reflect":
					if m.cropLen <= 0 {
						valid = false
						break
					}
					// reflect：不重复边界（-1 -> 1）；越界时在裁剪区间内反射。
					if q < 0 {
						q = -q
					}
					if q >= m.cropLen {
						q = 2*(m.cropLen-1) - q
					}
					for q < 0 || q >= m.cropLen {
						if q < 0 {
							q = -q
						} else {
							q = 2*(m.cropLen-1) - q
						}
					}
				case "edge":
					if m.cropLen <= 0 {
						valid = false
						break
					}
					if q < 0 {
						q = 0
					} else if q >= m.cropLen {
						q = m.cropLen - 1
					}
				default:
					if q < 0 || q >= m.cropLen {
						valid = false
						break
					}
				}
				if !valid {
					break
				}
				srcCoord := m.cropAt + q
				if srcCoord < 0 || srcCoord >= shape[d] {
					valid = false
					break
				}
				srcIdx += srcCoord * srcStrides[d]
			}
			if valid && len(src) > 0 {
				out[i] = src[srcIdx]
			} else if isConstant {
				out[i] = constVal
			}
		}
	})
	return wrapDense[T](outShape, out, pooledOut)
}

func normalizePads(pads []int64, ndim int) []int64 {
	if len(pads) == 2*ndim {
		return pads
	}
	if len(pads)%2 != 0 {
		out := make([]int64, 2*ndim)
		copy(out, pads)
		return out
	}

	// Accept trailing-dimension padding as produced by some PyTorch-exported models:
	// [last_begin, last_end, prev_begin, prev_end, ...]
	out := make([]int64, 2*ndim)
	pairs := len(pads) / 2
	for i := 0; i < pairs && i < ndim; i++ {
		dstDim := ndim - 1 - i
		out[dstDim] = pads[2*i]
		out[ndim+dstDim] = pads[2*i+1]
	}
	return out
}

// Tile
func opTile(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	repeats := toInt64Slice(inputs[1])
	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	case *tensor.Dense[float64]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	case *tensor.Dense[int64]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	case *tensor.Dense[int32]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	case *tensor.Dense[uint8]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	case *tensor.Dense[int8]:
		return []tensor.Tensor{tileDense(dt, repeats)}, nil
	default:
		return nil, fmt.Errorf("Tile: unsupported type %T", inputs[0])
	}
}

func tileDense[T tensor.Numeric](t *tensor.Dense[T], repeats []int64) *tensor.Dense[T] {
	shape := t.Shape()
	ndim := shape.NDim()
	outShape := make(tensor.Shape, ndim)
	for d := 0; d < ndim; d++ {
		outShape[d] = shape[d] * int(repeats[d])
	}
	src := t.Data()
	out := make([]T, outShape.Size())
	srcStrides := tensor.Strides(shape)
	outStrides := tensor.Strides(outShape)

	for i := 0; i < len(out); i++ {
		srcIdx := 0
		rem := i
		for d := 0; d < ndim; d++ {
			coord := rem / outStrides[d]
			rem %= outStrides[d]
			srcIdx += (coord % shape[d]) * srcStrides[d]
		}
		out[i] = src[srcIdx]
	}
	return tensor.NewDense[T](outShape, out)
}

// Helper: extract int64 slice from tensor
func toInt64Slice(t tensor.Tensor) []int64 {
	switch dt := t.(type) {
	case *tensor.Dense[int64]:
		return dt.Data()
	case *tensor.Dense[int32]:
		data := make([]int64, dt.Len())
		for i, v := range dt.Data() {
			data[i] = int64(v)
		}
		return data
	default:
		return nil
	}
}
