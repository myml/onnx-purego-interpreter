package ops

import (
	"fmt"
	"math"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// opLRN implements Local Response Normalization (across channels).
func opLRN(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	alpha := float64(node.GetAttrFloat("alpha", 0.0001))
	beta := float64(node.GetAttrFloat("beta", 0.75))
	bias := float64(node.GetAttrFloat("bias", 1.0))
	size := int(node.GetAttrInt("size", 5))

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{lrnF32(x, size, alpha, beta, bias)}, nil
	default:
		return nil, fmt.Errorf("LRN: unsupported type %T", inputs[0])
	}
}

func lrnF32(x *tensor.Dense[float32], size int, alpha, beta, bias float64) *tensor.Dense[float32] {
	s := x.Shape() // [N, C, H, W]
	N, C, H, W := s[0], s[1], s[2], s[3]
	HW := H * W
	data := x.Data()
	out := make([]float32, len(data))
	half := size / 2

	for n := 0; n < N; n++ {
		nBase := n * C * HW
		for c := 0; c < C; c++ {
			cStart := c - half
			if cStart < 0 {
				cStart = 0
			}
			cEnd := c + half + 1
			if cEnd > C {
				cEnd = C
			}
			for hw := 0; hw < HW; hw++ {
				idx := nBase + c*HW + hw
				var sqSum float64
				for cc := cStart; cc < cEnd; cc++ {
					v := float64(data[nBase+cc*HW+hw])
					sqSum += v * v
				}
				norm := math.Pow(bias+alpha/float64(size)*sqSum, beta)
				out[idx] = float32(float64(data[idx]) / norm)
			}
		}
	}
	return tensor.NewDense[float32](s.Clone(), out)
}

func opBatchNormalization(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	// inputs: X, scale, B, input_mean, input_var
	epsilon := float64(node.GetAttrFloat("epsilon", 1e-5))

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		scale := inputs[1].(*tensor.Dense[float32])
		bias := inputs[2].(*tensor.Dense[float32])
		mean := inputs[3].(*tensor.Dense[float32])
		variance := inputs[4].(*tensor.Dense[float32])
		out := batchNorm(x, scale, bias, mean, variance, epsilon)
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[float64]:
		scale := inputs[1].(*tensor.Dense[float64])
		bias := inputs[2].(*tensor.Dense[float64])
		mean := inputs[3].(*tensor.Dense[float64])
		variance := inputs[4].(*tensor.Dense[float64])
		out := batchNorm(x, scale, bias, mean, variance, epsilon)
		return []tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("BatchNormalization: unsupported type %T", inputs[0])
	}
}

func batchNorm[T tensor.Numeric](x, scale, bias, mean, variance *tensor.Dense[T], epsilon float64) *tensor.Dense[T] {
	xShape := x.Shape() // [N, C, ...spatial...]
	N, C := xShape[0], xShape[1]
	spatialSize := 1
	for i := 2; i < xShape.NDim(); i++ {
		spatialSize *= xShape[i]
	}

	outData := make([]T, x.Len())
	xData := x.Data()
	scaleData := scale.Data()
	biasData := bias.Data()
	meanData := mean.Data()
	varData := variance.Data()

	for n := 0; n < N; n++ {
		for c := 0; c < C; c++ {
			s := float64(scaleData[c])
			b := float64(biasData[c])
			m := float64(meanData[c])
			v := float64(varData[c])
			invStd := s / math.Sqrt(v+epsilon)

			base := n*C*spatialSize + c*spatialSize
			xSlice := xData[base : base+spatialSize] // BCE
			oSlice := outData[base : base+spatialSize] // BCE
			for i := 0; i < spatialSize; i++ {
				oSlice[i] = T((float64(xSlice[i])-m)*invStd + b)
			}
		}
	}

	return tensor.NewDense[T](xShape.Clone(), outData)
}
// LayerNormalization
func opLayerNormalization(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	axis := int(node.GetAttrInt("axis", -1))
	epsilon := float64(node.GetAttrFloat("epsilon", 1e-5))
	nOut := len(node.Outputs)
	if nOut > 3 {
		return nil, fmt.Errorf("LayerNormalization: at most 3 outputs (Y, Mean, InvStdDev), got %d", nOut)
	}
	// opset 17+ 的 LayerNormalization 可额外输出 Mean 与 InvStdDev；仅当节点声明多个输出时计算。
	wantStats := nOut > 1
	if wantStats {
		if st := node.GetAttrInt("stash_type", 1); st != 1 {
			return nil, fmt.Errorf("LayerNormalization: stash_type=%d is not supported for Mean/InvStdDev outputs", st)
		}
	}

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		ndim := x.Shape().NDim()
		if axis < 0 {
			axis += ndim
		}
		if axis < 0 || axis >= ndim {
			return nil, fmt.Errorf("LayerNormalization: axis=%d out of range for rank %d", axis, ndim)
		}
		scale := inputs[1].(*tensor.Dense[float32])
		var bias *tensor.Dense[float32]
		if len(inputs) > 2 && inputs[2] != nil {
			bias = inputs[2].(*tensor.Dense[float32])
		}
		innerSize := 1
		for d := axis; d < ndim; d++ {
			innerSize *= x.Shape()[d]
		}
		if scale.Len() != innerSize {
			return nil, fmt.Errorf("LayerNormalization: scale has %d elements, want %d for shape %v axis %d", scale.Len(), innerSize, x.Shape(), axis)
		}
		if bias != nil && bias.Len() != innerSize {
			return nil, fmt.Errorf("LayerNormalization: bias has %d elements, want %d for shape %v axis %d", bias.Len(), innerSize, x.Shape(), axis)
		}
		if !wantStats {
			return []tensor.Tensor{layerNormF32(x, scale, bias, axis, epsilon)}, nil
		}
		y, mean, invStd := layerNormF32Stats(x, scale, bias, axis, epsilon, true)
		outs := make([]tensor.Tensor, nOut)
		outs[0] = y
		if nOut > 1 {
			outs[1] = mean
		}
		if nOut > 2 {
			outs[2] = invStd
		}
		return outs, nil
	case *tensor.Dense[float64]:
		ndim := x.Shape().NDim()
		if axis < 0 {
			axis += ndim
		}
		if axis < 0 || axis >= ndim {
			return nil, fmt.Errorf("LayerNormalization: axis=%d out of range for rank %d", axis, ndim)
		}
		scale := inputs[1].(*tensor.Dense[float64])
		var bias *tensor.Dense[float64]
		if len(inputs) > 2 && inputs[2] != nil {
			bias = inputs[2].(*tensor.Dense[float64])
		}
		innerSize := 1
		for d := axis; d < ndim; d++ {
			innerSize *= x.Shape()[d]
		}
		if scale.Len() != innerSize {
			return nil, fmt.Errorf("LayerNormalization: scale has %d elements, want %d for shape %v axis %d", scale.Len(), innerSize, x.Shape(), axis)
		}
		if bias != nil && bias.Len() != innerSize {
			return nil, fmt.Errorf("LayerNormalization: bias has %d elements, want %d for shape %v axis %d", bias.Len(), innerSize, x.Shape(), axis)
		}
		if !wantStats {
			return []tensor.Tensor{layerNormF64(x, scale, bias, axis, epsilon)}, nil
		}
		// stash_type 默认 1（FLOAT）：Mean/InvStdDev 以 float32 输出，即使 X 为 float64。
		y, mean, invStd := layerNormF64Stats(x, scale, bias, axis, epsilon, true)
		outs := make([]tensor.Tensor, nOut)
		outs[0] = y
		if nOut > 1 {
			outs[1] = mean
		}
		if nOut > 2 {
			outs[2] = invStd
		}
		return outs, nil
	default:
		return nil, fmt.Errorf("LayerNormalization: unsupported type %T", inputs[0])
	}
}

// layerNormF32 只计算 Y，供单输出路径与历史调用方使用。
func layerNormF32(x, scale, bias *tensor.Dense[float32], axis int, epsilon float64) *tensor.Dense[float32] {
	y, _, _ := layerNormF32Stats(x, scale, bias, axis, epsilon, false)
	return y
}

// layerNormF32Stats 计算 LayerNormalization 的 Y；wantStats 为 true 时同时计算
// Mean 与 InvStdDev：形状与 X 同秩、axis 及之后的维度置 1；dtype 为 FLOAT（stash_type=1）。
// 该语义自 opset 17 引入；调用方负责版本/属性校验。计算顺序与原有实现一致。
func layerNormF32Stats(x, scale, bias *tensor.Dense[float32], axis int, epsilon float64, wantStats bool) (*tensor.Dense[float32], *tensor.Dense[float32], *tensor.Dense[float32]) {
	return layerNormCore[float32](x, scale, bias, axis, epsilon, wantStats)
}

// layerNormF64 只计算 float64 的 Y。
func layerNormF64(x, scale, bias *tensor.Dense[float64], axis int, epsilon float64) *tensor.Dense[float64] {
	y, _, _ := layerNormCore[float64](x, scale, bias, axis, epsilon, false)
	return y
}

// layerNormF64Stats 计算 float64 的 Y 与 Mean/InvStdDev；stash_type=1 时 Mean/InvStdDev
// 仍为 float32（ONNX U 类型仅允许 float/bf16），计算本身使用 float64 精度。
func layerNormF64Stats(x, scale, bias *tensor.Dense[float64], axis int, epsilon float64, wantStats bool) (*tensor.Dense[float64], *tensor.Dense[float32], *tensor.Dense[float32]) {
	return layerNormCore[float64](x, scale, bias, axis, epsilon, wantStats)
}

// layerNormCore 是 LayerNormalization 的通用实现：按 X 的 dtype 输出 Y，
// Mean/InvStdDev 始终为 float32（当前仅支持 stash_type=1）；中间统计使用 float64 精度。
func layerNormCore[T tensor.Numeric](x, scale, bias *tensor.Dense[T], axis int, epsilon float64, wantStats bool) (*tensor.Dense[T], *tensor.Dense[float32], *tensor.Dense[float32]) {
	shape := x.Shape()
	ndim := shape.NDim()
	if axis < 0 {
		axis += ndim
	}
	if axis < 0 || axis >= ndim {
		// 非法 axis 由 opLayerNormalization 先行校验；此处仅返回 nil 防止直接调用 panic。
		return nil, nil, nil
	}

	outerSize := 1
	for d := 0; d < axis; d++ {
		outerSize *= shape[d]
	}
	innerSize := 1
	for d := axis; d < ndim; d++ {
		innerSize *= shape[d]
	}

	xData := x.Data()
	out := make([]T, len(xData))
	scaleData := scale.Data()
	var biasData []T
	if bias != nil {
		biasData = bias.Data()
	}
	var meanData, invStdData []float32
	if wantStats {
		meanData = make([]float32, outerSize)
		invStdData = make([]float32, outerSize)
	}

	for o := 0; o < outerSize; o++ {
		base := o * innerSize
		xSlice := xData[base : base+innerSize] // BCE
		oSlice := out[base : base+innerSize]   // BCE
		// Compute mean
		var sum float64
		for i := 0; i < innerSize; i++ {
			sum += float64(xSlice[i])
		}
		mean := sum / float64(innerSize)
		// Compute variance
		var varSum float64
		for i := 0; i < innerSize; i++ {
			d := float64(xSlice[i]) - mean
			varSum += d * d
		}
		variance := varSum / float64(innerSize)
		invStd := 1.0 / math.Sqrt(variance+epsilon)
		if wantStats {
			meanData[o] = float32(mean)
			invStdData[o] = float32(invStd)
		}

		for i := 0; i < innerSize; i++ {
			v := (float64(xSlice[i]) - mean) * invStd
			v *= float64(scaleData[i])
			if biasData != nil {
				v += float64(biasData[i])
			}
			oSlice[i] = T(v)
		}
	}

	statsShape := shape.Clone()
	for d := axis; d < ndim; d++ {
		statsShape[d] = 1
	}
	var mean, invStd *tensor.Dense[float32]
	if wantStats {
		mean = tensor.NewDense[float32](statsShape.Clone(), meanData)
		invStd = tensor.NewDense[float32](statsShape, invStdData)
	}
	return tensor.NewDense[T](shape.Clone(), out), mean, invStd
}

// InstanceNormalization: Y = scale * (X - mean) / sqrt(var + epsilon) + bias
// Per-instance, per-channel normalization.
func opInstanceNormalization(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	epsilon := float64(node.GetAttrFloat("epsilon", 1e-5))

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		scale := inputs[1].(*tensor.Dense[float32])
		bias := inputs[2].(*tensor.Dense[float32])
		return []tensor.Tensor{instanceNormF32(x, scale, bias, epsilon)}, nil
	default:
		return nil, fmt.Errorf("InstanceNormalization: unsupported type %T", inputs[0])
	}
}

func instanceNormF32(x, scale, bias *tensor.Dense[float32], epsilon float64) *tensor.Dense[float32] {
	s := x.Shape() // [N, C, H, W, ...]
	N, C := s[0], s[1]
	spatialSize := 1
	for i := 2; i < s.NDim(); i++ {
		spatialSize *= s[i]
	}

	xData := x.Data()
	scaleData := scale.Data()
	biasData := bias.Data()
	out := make([]float32, len(xData))

	for n := 0; n < N; n++ {
		for c := 0; c < C; c++ {
			base := n*C*spatialSize + c*spatialSize
			xSlice := xData[base : base+spatialSize] // BCE
			oSlice := out[base : base+spatialSize]    // BCE
			// Compute mean
			var sum float64
			for i := 0; i < spatialSize; i++ {
				sum += float64(xSlice[i])
			}
			mean := sum / float64(spatialSize)
			// Compute variance
			var varSum float64
			for i := 0; i < spatialSize; i++ {
				d := float64(xSlice[i]) - mean
				varSum += d * d
			}
			variance := varSum / float64(spatialSize)
			invStd := 1.0 / math.Sqrt(variance+epsilon)

			sc := float64(scaleData[c])
			b := float64(biasData[c])
			for i := 0; i < spatialSize; i++ {
				oSlice[i] = float32((float64(xSlice[i])-mean)*invStd*sc + b)
			}
		}
	}
	return tensor.NewDense[float32](s.Clone(), out)
}
