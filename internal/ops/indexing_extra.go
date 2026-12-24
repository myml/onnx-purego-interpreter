package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// ── Indexing ──

// validateScatterReduction 校验 ScatterElements/ScatterND 的 reduction 属性版本与取值：
// opset 16 引入 none/add/mul；opset 18 增加 min/max；未知版本按最新处理。
func validateScatterReduction(node *ir.Node, opName string) (string, error) {
	reduction := "none"
	if _, has := node.Attrs["reduction"]; has {
		reduction = node.GetAttrString("reduction", "none")
		if node.OpsetVersion > 0 && node.OpsetVersion < 16 {
			return "", fmt.Errorf("%s: reduction attribute requires opset >= 16", opName)
		}
	}
	switch reduction {
	case "none":
	case "add", "mul":
		if node.OpsetVersion > 0 && node.OpsetVersion < 16 {
			return "", fmt.Errorf("%s: reduction=%q requires opset >= 16", opName, reduction)
		}
	case "min", "max":
		if node.OpsetVersion > 0 && node.OpsetVersion < 18 {
			return "", fmt.Errorf("%s: reduction=%q requires opset >= 18", opName, reduction)
		}
	default:
		return "", fmt.Errorf("%s: invalid reduction %q", opName, reduction)
	}
	return reduction, nil
}

func opScatterElements(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 3 || inputs[0] == nil || inputs[1] == nil || inputs[2] == nil {
		return nil, fmt.Errorf("ScatterElements: expected 3 inputs (data, indices, updates)")
	}
	reduction, err := validateScatterReduction(node, "ScatterElements")
	if err != nil {
		return nil, err
	}
	shape := inputs[0].Shape()
	ndim := shape.NDim()
	if ndim == 0 {
		return nil, fmt.Errorf("ScatterElements: data must have rank >= 1")
	}
	axis := int(node.GetAttrInt("axis", 0))
	if axis < 0 {
		axis += ndim
	}
	if axis < 0 || axis >= ndim {
		return nil, fmt.Errorf("ScatterElements: axis %d out of range for rank %d", axis, ndim)
	}

	var idxShape tensor.Shape
	var idxVals []int64
	switch it := inputs[1].(type) {
	case *tensor.Dense[int64]:
		idxShape = it.Shape()
		idxVals = it.Data()
	case *tensor.Dense[int32]:
		idxShape = it.Shape()
		idxVals = make([]int64, len(it.Data()))
		for i, v := range it.Data() {
			idxVals[i] = int64(v)
		}
	default:
		return nil, fmt.Errorf("ScatterElements: unsupported indices type %T", inputs[1])
	}
	if idxShape.NDim() != ndim {
		return nil, fmt.Errorf("ScatterElements: indices rank %d must equal data rank %d", idxShape.NDim(), ndim)
	}
	for d := 0; d < ndim; d++ {
		if d != axis && idxShape[d] > shape[d] {
			return nil, fmt.Errorf("ScatterElements: indices dim %d is %d, exceeds data dim %d on non-axis dimension", d, idxShape[d], shape[d])
		}
	}
	if !inputs[2].Shape().Equal(idxShape) {
		return nil, fmt.Errorf("ScatterElements: updates shape %v must equal indices shape %v", inputs[2].Shape(), idxShape)
	}
	axisSize := shape[axis]
	normalized := make([]int64, len(idxVals))
	for i, raw := range idxVals {
		idx := raw
		if idx < 0 {
			idx += int64(axisSize)
		}
		if idx < 0 || idx >= int64(axisSize) {
			return nil, fmt.Errorf("ScatterElements: index %d out of range for axis %d with dim %d", raw, axis, axisSize)
		}
		normalized[i] = idx
	}
	normIdx := tensor.NewDense[int64](idxShape.Clone(), normalized)

	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		up, ok := inputs[2].(*tensor.Dense[float32])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	case *tensor.Dense[float64]:
		up, ok := inputs[2].(*tensor.Dense[float64])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	case *tensor.Dense[int32]:
		up, ok := inputs[2].(*tensor.Dense[int32])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	case *tensor.Dense[int64]:
		up, ok := inputs[2].(*tensor.Dense[int64])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	case *tensor.Dense[uint8]:
		up, ok := inputs[2].(*tensor.Dense[uint8])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	case *tensor.Dense[int8]:
		up, ok := inputs[2].(*tensor.Dense[int8])
		if !ok {
			return nil, fmt.Errorf("ScatterElements: updates type %T does not match data type %T", inputs[2], inputs[0])
		}
		return []tensor.Tensor{scatterElementsDense(dt, normIdx, up, axis, reduction)}, nil
	default:
		return nil, fmt.Errorf("ScatterElements: unsupported type %T", inputs[0])
	}
}

func scatterElementsDense[T tensor.Numeric](data *tensor.Dense[T], indices *tensor.Dense[int64], updates *tensor.Dense[T], axis int, reduction string) *tensor.Dense[T] {
	shape := data.Shape(); ndim := shape.NDim()
	if axis < 0 { axis += ndim }
	out := make([]T, data.Len())
	copy(out, data.Data())
	idxData := indices.Data(); updData := updates.Data()
	idxShape := indices.Shape()
	strides := tensor.Strides(shape); idxStrides := tensor.Strides(idxShape)
	for i := 0; i < len(idxData); i++ {
		outIdx := 0; rem := i
		for d := 0; d < ndim; d++ {
			coord := rem / idxStrides[d]; rem %= idxStrides[d]
			if d == axis {
				idx := int(idxData[i]); if idx < 0 { idx += shape[d] }
				outIdx += idx * strides[d]
			} else {
				outIdx += coord * strides[d]
			}
		}
		switch reduction {
		case "add":
			out[outIdx] += updData[i]
		case "mul":
			out[outIdx] *= updData[i]
		case "min":
			if updData[i] < out[outIdx] { out[outIdx] = updData[i] }
		case "max":
			if updData[i] > out[outIdx] { out[outIdx] = updData[i] }
		default: // "none"
			out[outIdx] = updData[i]
		}
	}
	return tensor.NewDense[T](shape.Clone(), out)
}

// ── Matrix ──

func opTrilu(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	upper := node.GetAttrInt("upper", 1) != 0
	k := 0
	if len(inputs) > 1 && inputs[1] != nil {
		if kt, ok := inputs[1].(*tensor.Dense[int64]); ok && kt.Len() > 0 { k = int(kt.Data()[0]) }
	}
	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{triluDense(x, upper, k)}, nil
	case *tensor.Dense[float64]:
		return []tensor.Tensor{triluDense(x, upper, k)}, nil
	case *tensor.Dense[int64]:
		return []tensor.Tensor{triluDense(x, upper, k)}, nil
	default:
		return nil, fmt.Errorf("Trilu: unsupported type %T", inputs[0])
	}
}

func triluDense[T tensor.Numeric](x *tensor.Dense[T], upper bool, k int) *tensor.Dense[T] {
	shape := x.Shape()
	ndim := shape.NDim()
	H, W := shape[ndim-2], shape[ndim-1]
	batchSize := x.Len() / (H * W)
	data := x.Data()
	out := make([]T, len(data))
	for b := 0; b < batchSize; b++ {
		base := b * H * W
		for i := 0; i < H; i++ {
			for j := 0; j < W; j++ {
				if upper {
					if j >= i+k { out[base+i*W+j] = data[base+i*W+j] }
				} else {
					if j <= i+k { out[base+i*W+j] = data[base+i*W+j] }
				}
			}
		}
	}
	return tensor.NewDense[T](shape.Clone(), out)
}

// ── EyeLike ──

func opEyeLike(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	k := int(node.GetAttrInt("k", 0))
	shape := inputs[0].Shape()
	if shape.NDim() != 2 { return nil, fmt.Errorf("EyeLike: requires 2D input") }
	rows, cols := shape[0], shape[1]
	out := make([]float32, rows*cols)
	for i := 0; i < rows; i++ {
		j := i + k
		if j >= 0 && j < cols { out[i*cols+j] = 1 }
	}
	return []tensor.Tensor{tensor.NewDense[float32](shape.Clone(), out)}, nil
}

// ── Compress ──

func opCompress(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	axis := int(node.GetAttrInt("axis", -1))
	cond := inputs[1].(*tensor.Dense[uint8]).Data()
	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		data := x.Data()
		shape := x.Shape()
		if axis < 0 {
			// Flatten mode
			var out []float32
			for i, c := range cond {
				if c != 0 && i < len(data) { out = append(out, data[i]) }
			}
			return []tensor.Tensor{tensor.NewDense[float32](tensor.Shape{len(out)}, out)}, nil
		}
		ndim := shape.NDim()
		if axis < 0 { axis += ndim }
		outerSize := 1; for d := 0; d < axis; d++ { outerSize *= shape[d] }
		axisSize := shape[axis]
		innerSize := 1; for d := axis + 1; d < ndim; d++ { innerSize *= shape[d] }
		// Count selected
		count := 0; for i := 0; i < axisSize && i < len(cond); i++ { if cond[i] != 0 { count++ } }
		outShape := shape.Clone(); outShape[axis] = count
		out := make([]float32, 0, outerSize*count*innerSize)
		for o := 0; o < outerSize; o++ {
			for a := 0; a < axisSize && a < len(cond); a++ {
				if cond[a] != 0 {
					base := (o*axisSize + a) * innerSize
					out = append(out, data[base:base+innerSize]...)
				}
			}
		}
		return []tensor.Tensor{tensor.NewDense[float32](outShape, out)}, nil
	default:
		return nil, fmt.Errorf("Compress: unsupported type %T", inputs[0])
	}
}

// ── Unique ──

func opUnique(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	sorted := node.GetAttrInt("sorted", 1) != 0
	_ = sorted
	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		data := x.Data()
		seen := make(map[float32]int)
		var unique []float32
		indices := make([]int64, len(data))
		var origIdx []int64
		for i, v := range data {
			if idx, ok := seen[v]; ok {
				indices[i] = int64(idx)
			} else {
				idx := len(unique)
				seen[v] = idx
				unique = append(unique, v)
				indices[i] = int64(idx)
				origIdx = append(origIdx, int64(i))
			}
		}
		counts := make([]int64, len(unique))
		for _, idx := range indices { counts[idx]++ }
		return []tensor.Tensor{
			tensor.NewDense[float32](tensor.Shape{len(unique)}, unique),
			tensor.NewDense[int64](tensor.Shape{len(origIdx)}, origIdx),
			tensor.NewDense[int64](tensor.Shape{len(indices)}, indices),
			tensor.NewDense[int64](tensor.Shape{len(counts)}, counts),
		}, nil
	default:
		return nil, fmt.Errorf("Unique: unsupported type %T", inputs[0])
	}
}
