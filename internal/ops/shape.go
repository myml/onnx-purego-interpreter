package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

func opReshape(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	data := inputs[0]
	shapeT := inputs[1]

	// Shape tensor must be int64
	shapeDense, ok := shapeT.(*tensor.Dense[int64])
	if !ok {
		return nil, fmt.Errorf("Reshape: shape input must be int64, got %T", shapeT)
	}

	newShape := make(tensor.Shape, shapeDense.Len())
	totalSize := data.Shape().Size()
	unknownIdx := -1
	// Reshape-14 的 allowzero：0 表示显式零维，而不是沿用输入维度。
	// 仅 opset >= 14 生效（未知版本 <=0 按属性存在处理）；更早版本忽略该属性，保持旧语义。
	allowZero := node.GetAttrInt("allowzero", 0) != 0
	if node.OpsetVersion > 0 && node.OpsetVersion < 14 {
		allowZero = false
	}

	for i, v := range shapeDense.Data() {
		if v == 0 && !allowZero {
			// allowzero=0：0 means keep original dimension
			if i < data.Shape().NDim() {
				newShape[i] = data.Shape()[i]
			} else {
				newShape[i] = 1
			}
		} else if v == 0 {
			// allowzero=1：0 是显式的零维
			newShape[i] = 0
		} else if v == -1 {
			unknownIdx = i
			newShape[i] = -1
		} else {
			newShape[i] = int(v)
		}
	}

	if unknownIdx >= 0 {
		known := 1
		for i, v := range newShape {
			if i != unknownIdx {
				known *= v
			}
		}
		if known == 0 {
			return nil, fmt.Errorf("Reshape: cannot infer dimension with zero-size known dimensions")
		}
		newShape[unknownIdx] = totalSize / known
	}
	if newShape.Size() != totalSize {
		return nil, fmt.Errorf("Reshape: cannot reshape %v (size %d) to %v (size %d)", data.Shape(), totalSize, newShape, newShape.Size())
	}

	// Create new tensor with copied data
	out := reshapeTensor(data, newShape)
	if out == nil {
		return nil, fmt.Errorf("Reshape: unsupported type %T", data)
	}
	return []tensor.Tensor{out}, nil
}

func opShape(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) == 0 || inputs[0] == nil {
		return nil, fmt.Errorf("Shape: no input")
	}
	s := inputs[0].Shape()
	data := make([]int64, len(s))
	for i, d := range s {
		data[i] = int64(d)
	}
	return []tensor.Tensor{tensor.NewDense[int64](tensor.Shape{len(s)}, data)}, nil
}

func reshapeTensor(t tensor.Tensor, newShape tensor.Shape) tensor.Tensor {
	switch dt := t.(type) {
	case *tensor.Dense[float32]:
		return dt.Reshape(newShape)
	case *tensor.Dense[float64]:
		return dt.Reshape(newShape)
	case *tensor.Dense[int32]:
		return dt.Reshape(newShape)
	case *tensor.Dense[int64]:
		return dt.Reshape(newShape)
	case *tensor.Dense[uint8]:
		return dt.Reshape(newShape)
	case *tensor.Dense[int8]:
		return dt.Reshape(newShape)
	default:
		return nil
	}
}

func opTranspose(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	t := inputs[0]
	perm := node.GetAttrInts("perm", nil)

	switch dt := t.(type) {
	case *tensor.Dense[float32]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[float64]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[int32]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[int64]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[uint8]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[int8]:
		out, err := transposeDense(dt, perm)
		if err != nil {
			return nil, fmt.Errorf("Transpose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("Transpose: unsupported type %T", t)
	}
}

func transposeDense[T tensor.Numeric](t *tensor.Dense[T], perm []int64) (*tensor.Dense[T], error) {
	shape := t.Shape()
	ndim := shape.NDim()

	// Default perm: reverse dimensions
	if perm == nil {
		perm = make([]int64, ndim)
		for i := range perm {
			perm[i] = int64(ndim - 1 - i)
		}
	}

	newShape := make(tensor.Shape, ndim)
	for i, p := range perm {
		newShape[i] = shape[int(p)]
	}

	data := make([]T, t.Len())
	src := t.Data()
	if t.Len() == 0 {
		return tensor.NewDense[T](newShape, data), nil
	}
	if ndim <= 1 {
		copy(data, src)
		return tensor.NewDense[T](newShape, data), nil
	}

	srcStrides := tensor.Strides(shape)
	// dst 次元 d に対応する src ストライド
	sstr := make([]int, ndim)
	for d := 0; d < ndim; d++ {
		sstr[d] = srcStrides[int(perm[d])]
	}
	// 出力は最内次元の連続ラン単位で書く(perm が最終軸を保つ場合は copy)。
	// 外側座標はカウンタの差分更新で回し、毎要素の除算を排除する。
	innerN := newShape[ndim-1]
	innerS := sstr[ndim-1]
	outer := t.Len() / innerN
	outerStrides := make([]int, ndim-1)
	os := 1
	for d := ndim - 2; d >= 0; d-- {
		outerStrides[d] = os
		os *= newShape[d]
	}

	workers := 1
	if t.Len() >= elementwiseParallelMin && outer > 1 {
		workers = activeActConfig.ParallelOpsWorkers()
	}
	forEachRangeParallel(outer, workers, func(lo, hi int) {
		// 範囲先頭のみ除算で座標と srcBase を求め、以後は差分更新
		coords := make([]int, ndim-1)
		srcBase := 0
		rem := lo
		for d := 0; d < ndim-1; d++ {
			c := rem / outerStrides[d]
			rem %= outerStrides[d]
			coords[d] = c
			srcBase += c * sstr[d]
		}
		for o := lo; o < hi; o++ {
			dstOff := o * innerN
			if innerS == 1 {
				copy(data[dstOff:dstOff+innerN], src[srcBase:srcBase+innerN])
			} else {
				s := srcBase
				row := data[dstOff : dstOff+innerN : dstOff+innerN]
				for k := range row {
					row[k] = src[s]
					s += innerS
				}
			}
			for d := ndim - 2; d >= 0; d-- {
				coords[d]++
				srcBase += sstr[d]
				if coords[d] < newShape[d] {
					break
				}
				srcBase -= coords[d] * sstr[d]
				coords[d] = 0
			}
		}
	})

	return tensor.NewDense[T](newShape, data), nil
}

func opSqueeze(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	t := inputs[0]
	shape := t.Shape()

	// Axes from second input (opset 13+) or attribute (opset < 13)
	var axes []int
	if len(inputs) > 1 && inputs[1] != nil {
		axesT := inputs[1].(*tensor.Dense[int64])
		for _, v := range axesT.Data() {
			a := int(v)
			if a < 0 {
				a += shape.NDim()
			}
			axes = append(axes, a)
		}
	} else {
		attrAxes := node.GetAttrInts("axes", nil)
		if attrAxes != nil {
			for _, v := range attrAxes {
				a := int(v)
				if a < 0 {
					a += shape.NDim()
				}
				axes = append(axes, a)
			}
		} else {
			// Squeeze all dims of size 1
			for i, d := range shape {
				if d == 1 {
					axes = append(axes, i)
				}
			}
		}
	}

	axesSet := make(map[int]bool)
	for _, a := range axes {
		axesSet[a] = true
	}

	var newShape tensor.Shape
	for i, d := range shape {
		if !axesSet[i] {
			newShape = append(newShape, d)
		}
	}

	if len(newShape) == 0 {
		newShape = tensor.Shape{}
	}

	out := reshapeTensor(t, newShape)
	if out == nil {
		return nil, fmt.Errorf("Squeeze: unsupported type %T", t)
	}
	return []tensor.Tensor{out}, nil
}

func opUnsqueeze(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	t := inputs[0]
	shape := t.Shape()

	// Axes from second input (opset 13+) or attribute
	var axes []int
	if len(inputs) > 1 && inputs[1] != nil {
		axesT := inputs[1].(*tensor.Dense[int64])
		for _, v := range axesT.Data() {
			axes = append(axes, int(v))
		}
	} else {
		attrAxes := node.GetAttrInts("axes", nil)
		for _, v := range attrAxes {
			axes = append(axes, int(v))
		}
	}

	newNdim := shape.NDim() + len(axes)

	// Normalize negative axes
	for i, a := range axes {
		if a < 0 {
			axes[i] = a + newNdim
		}
	}

	axesSet := make(map[int]bool)
	for _, a := range axes {
		axesSet[a] = true
	}

	newShape := make(tensor.Shape, newNdim)
	srcIdx := 0
	for i := 0; i < newNdim; i++ {
		if axesSet[i] {
			newShape[i] = 1
		} else {
			newShape[i] = shape[srcIdx]
			srcIdx++
		}
	}

	out := reshapeTensor(t, newShape)
	if out == nil {
		return nil, fmt.Errorf("Unsqueeze: unsupported type %T", t)
	}
	return []tensor.Tensor{out}, nil
}

func opFlatten(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	t := inputs[0]
	shape := t.Shape()
	axis := int(node.GetAttrInt("axis", 1))

	if axis < 0 {
		axis += shape.NDim()
	}

	dim0 := 1
	for i := 0; i < axis; i++ {
		dim0 *= shape[i]
	}
	dim1 := 1
	for i := axis; i < shape.NDim(); i++ {
		dim1 *= shape[i]
	}

	newShape := tensor.Shape{dim0, dim1}
	out := reshapeTensor(t, newShape)
	if out == nil {
		return nil, fmt.Errorf("Flatten: unsupported type %T", t)
	}
	return []tensor.Tensor{out}, nil
}

func opConcat(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	axis := int(node.GetAttrInt("axis", 0))

	filtered := make([]tensor.Tensor, 0, len(inputs))
	for _, input := range inputs {
		if input != nil {
			filtered = append(filtered, input)
		}
	}
	if len(filtered) == 0 {
		return nil, fmt.Errorf("Concat: no inputs")
	}
	if len(filtered) == 1 {
		return []tensor.Tensor{filtered[0]}, nil
	}

	switch filtered[0].(type) {
	case *tensor.Dense[float32]:
		return concatTyped[float32](filtered, axis)
	case *tensor.Dense[float64]:
		return concatTyped[float64](filtered, axis)
	case *tensor.Dense[int32]:
		return concatTyped[int32](filtered, axis)
	case *tensor.Dense[int64]:
		return concatTyped[int64](filtered, axis)
	case *tensor.Dense[uint8]:
		return concatTyped[uint8](filtered, axis)
	case *tensor.Dense[int8]:
		return concatTyped[int8](filtered, axis)
	default:
		return nil, fmt.Errorf("Concat: unsupported type %T", filtered[0])
	}
}

func concatTyped[T tensor.Numeric](inputs []tensor.Tensor, axis int) ([]tensor.Tensor, error) {
	tensors := make([]*tensor.Dense[T], len(inputs))
	for i, inp := range inputs {
		t, ok := inp.(*tensor.Dense[T])
		if !ok {
			return nil, fmt.Errorf("Concat: type mismatch at input %d", i)
		}
		tensors[i] = t
	}

	shape := tensors[0].Shape()
	ndim := shape.NDim()
	if axis < 0 {
		axis += ndim
	}

	// Compute output shape
	outShape := shape.Clone()
	totalAxis := shape[axis]
	for i := 1; i < len(tensors); i++ {
		totalAxis += tensors[i].Shape()[axis]
	}
	outShape[axis] = totalAxis

	outData := make([]T, outShape.Size())

	// Copy data
	outerSize := 1
	for i := 0; i < axis; i++ {
		outerSize *= outShape[i]
	}
	innerSize := 1
	for i := axis + 1; i < ndim; i++ {
		innerSize *= outShape[i]
	}

	outOffset := 0
	for outer := 0; outer < outerSize; outer++ {
		for _, t := range tensors {
			chunkSize := t.Shape()[axis] * innerSize
			srcOffset := outer * chunkSize
			copy(outData[outOffset:outOffset+chunkSize], t.Data()[srcOffset:srcOffset+chunkSize])
			outOffset += chunkSize
		}
	}

	return []tensor.Tensor{tensor.NewDense[T](outShape, outData)}, nil
}

func opSplit(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	axis := int(node.GetAttrInt("axis", 0))

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return splitDense(x, node, inputs, axis)
	case *tensor.Dense[float64]:
		return splitDense(x, node, inputs, axis)
	case *tensor.Dense[int32]:
		return splitDense(x, node, inputs, axis)
	case *tensor.Dense[int64]:
		return splitDense(x, node, inputs, axis)
	case *tensor.Dense[uint8]:
		return splitDense(x, node, inputs, axis)
	case *tensor.Dense[int8]:
		return splitDense(x, node, inputs, axis)
	default:
		return nil, fmt.Errorf("Split: unsupported type %T", inputs[0])
	}
}

// validateSplitSizes 校验 split 输入/属性的分块：数量与声明输出数一致（若已声明）、
// 每块非负、总和等于被切分轴长度。旧版本与新版本执行同一校验，避免静默越界。
func validateSplitSizes(splits []int, nOut, axisSize int, source string) error {
	if nOut > 0 && len(splits) != nOut {
		return fmt.Errorf("Split: %s has %d split sizes but node declares %d outputs", source, len(splits), nOut)
	}
	sum := 0
	for i, s := range splits {
		if s < 0 {
			return fmt.Errorf("Split: %s[%d]=%d must be non-negative", source, i, s)
		}
		sum += s
	}
	if sum != axisSize {
		return fmt.Errorf("Split: %s sums to %d, want axis size %d", source, sum, axisSize)
	}
	return nil
}

// splitSizesForNumOutputs 计算 Split-18 num_outputs 的分块大小。
// 可整除时均分；不可整除时前 n-1 块为 ceil(axis/n)、最后一块为剩余；
// 当 n > axisSize 时，参考实现的切片结果是前 axisSize 块各 1、其余块为 0。
func splitSizesForNumOutputs(axisSize, numOutputs int) []int {
	splits := make([]int, numOutputs)
	if numOutputs > axisSize {
		for i := 0; i < axisSize; i++ {
			splits[i] = 1
		}
		return splits
	}
	div := axisSize / numOutputs
	if axisSize%numOutputs != 0 {
		div++
	}
	for i := 0; i < numOutputs-1; i++ {
		splits[i] = div
	}
	splits[numOutputs-1] = axisSize - div*(numOutputs-1)
	return splits
}

func splitDense[T tensor.Numeric](x *tensor.Dense[T], node *ir.Node, inputs []tensor.Tensor, axis int) ([]tensor.Tensor, error) {
	shape := x.Shape()
	ndim := shape.NDim()
	if axis < 0 {
		axis += ndim
	}
	if axis < 0 || axis >= ndim {
		return nil, fmt.Errorf("Split: axis %d out of range for rank %d", axis, ndim)
	}
	axisSize := shape[axis]

	var splits []int
	nOut := len(node.Outputs)
	// num_outputs 是 Split-18 新增属性；旧版本忽略它，保持旧语义；未知版本按存在处理。
	numOutputsProvided := (node.OpsetVersion <= 0 || node.OpsetVersion >= 18) && node.Attrs["num_outputs"] != nil

	// 1) split 输入（Split-13+ 的可选输入）：存在即生效，长度/取值不合法必须显式报错，
	// 不能静默回退到 num_outputs 或输出数。
	if len(inputs) > 1 && inputs[1] != nil {
		if numOutputsProvided {
			return nil, fmt.Errorf("Split: 'split' input and 'num_outputs' attribute must not both be specified")
		}
		sp, ok := inputs[1].(*tensor.Dense[int64])
		if !ok {
			return nil, fmt.Errorf("Split: split input must be int64, got %T", inputs[1])
		}
		for _, v := range sp.Data() {
			splits = append(splits, int(v))
		}
		if err := validateSplitSizes(splits, nOut, axisSize, "split input"); err != nil {
			return nil, err
		}
	} else if _, hasSplitAttr := node.Attrs["split"]; hasSplitAttr {
		// 2) split 属性（旧版本布局；Split-13 起被输入取代）。
		for _, v := range node.GetAttrInts("split", nil) {
			splits = append(splits, int(v))
		}
		if err := validateSplitSizes(splits, nOut, axisSize, "split attribute"); err != nil {
			return nil, err
		}
	}

	if len(splits) == 0 {
		// 3) num_outputs（Split-18）或按声明输出数回退。
		numOutputs := 0
		if numOutputsProvided {
			numOutputs = int(node.GetAttrInt("num_outputs", 0))
			if numOutputs <= 0 {
				return nil, fmt.Errorf("Split: num_outputs must be positive, got %d", numOutputs)
			}
			if nOut > 0 && nOut != numOutputs {
				return nil, fmt.Errorf("Split: num_outputs=%d does not match %d declared outputs", numOutputs, nOut)
			}
		}
		newSemantics := node.OpsetVersion >= 18 || (node.OpsetVersion <= 0 && numOutputs > 0)
		if numOutputs == 0 {
			numOutputs = nOut
			if numOutputs == 0 {
				numOutputs = 2
			}
		}
		if newSemantics {
			// Split-18：不可整除时前 n-1 块取 ceil(axisSize/n)，最后一块更小；
			// num_outputs > axisSize 时与 ONNX 参考实现一致：前 axisSize 块各 1，其余为 0。
			splits = append(splits, splitSizesForNumOutputs(axisSize, numOutputs)...)
		} else {
			// 旧版本兼容路径：保持原先"余数加到末块"的行为。
			splitSize := axisSize / numOutputs
			for i := 0; i < numOutputs; i++ {
				splits = append(splits, splitSize)
			}
			rem := axisSize - splitSize*numOutputs
			if rem > 0 {
				splits[len(splits)-1] += rem
			}
		}
	}

	outerSize := 1
	for i := 0; i < axis; i++ {
		outerSize *= shape[i]
	}
	innerSize := 1
	for i := axis + 1; i < ndim; i++ {
		innerSize *= shape[i]
	}

	xData := x.Data()
	var outputs []tensor.Tensor
	axisOffset := 0

	for _, splitSize := range splits {
		outShape := shape.Clone()
		outShape[axis] = splitSize
		outData := make([]T, outShape.Size())

		for outer := 0; outer < outerSize; outer++ {
			srcBase := outer*axisSize*innerSize + axisOffset*innerSize
			dstBase := outer * splitSize * innerSize
			for s := 0; s < splitSize; s++ {
				copy(outData[dstBase+s*innerSize:dstBase+(s+1)*innerSize],
					xData[srcBase+s*innerSize:srcBase+(s+1)*innerSize])
			}
		}

		outputs = append(outputs, tensor.NewDense[T](outShape, outData))
		axisOffset += splitSize
	}

	return outputs, nil
}
