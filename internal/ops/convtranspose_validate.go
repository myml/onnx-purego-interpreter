package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// ConvTranspose 属性校验与 auto_pad / output_shape 预处理。
//
// 实现放在独立文件；conv.go 仅在 opConvTranspose 入口调用本校验/预处理（不修改性能内核）：
//   - 校验 auto_pad 取值、auto_pad 与 pads 的互斥；
//   - auto_pad SAME_UPPER / SAME_LOWER：按 ONNX 公式（含 output_padding / output_shape）
//     计算每轴 pads，复制节点后交给既有内核；
//   - output_shape（未配合非 NOTSET auto_pad 时）：按 ORT/ONNX 行为忽略显式 pads，
//     由总 padding 反推 pads（多出的 padding 放起始侧，与 ORT 对齐），并校验可达性；
//   - auto_pad VALID 等价 pads=0；与 output_shape 组合显式报错；
//   - 其余情况保持既有内核行为。

func prepareConvTransposeNode(node *ir.Node, inputs []tensor.Tensor) (*ir.Node, error) {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return nil, fmt.Errorf("ConvTranspose: expected X and W inputs")
	}
	autoPad := node.GetAttrString("auto_pad", "NOTSET")
	if autoPad == "" {
		autoPad = "NOTSET"
	}
	switch autoPad {
	case "NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID":
	default:
		return nil, fmt.Errorf("ConvTranspose: invalid auto_pad %q (must be NOTSET, SAME_UPPER, SAME_LOWER, or VALID)", autoPad)
	}
	_, hasPads := node.Attrs["pads"]
	_, hasOutputShape := node.Attrs["output_shape"]
	if autoPad != "NOTSET" && hasPads {
		return nil, fmt.Errorf("ConvTranspose: pads attribute cannot be used together with auto_pad=%s", autoPad)
	}
	if autoPad == "VALID" && hasOutputShape {
		return nil, fmt.Errorf("ConvTranspose: output_shape cannot be combined with auto_pad=VALID")
	}
	// 常规路径（显式 pads 或默认 0 padding，无 output_shape）：不动，交既有内核。
	if autoPad == "VALID" || (autoPad == "NOTSET" && !hasOutputShape) {
		return node, nil
	}

	xShape := inputs[0].Shape()
	wShape := inputs[1].Shape()
	if xShape.NDim() != 3 && xShape.NDim() != 4 {
		return nil, fmt.Errorf("ConvTranspose: auto_pad/output_shape requires 3D (1-D) or 4D (2-D) input, got %v", xShape)
	}
	if wShape.NDim() != xShape.NDim() {
		return nil, fmt.Errorf("ConvTranspose: input rank %d and weight rank %d must match", xShape.NDim(), wShape.NDim())
	}
	rank := xShape.NDim() - 2

	ones := func() []int64 {
		v := make([]int64, rank)
		for i := range v {
			v[i] = 1
		}
		return v
	}
	zeros := func() []int64 {
		return make([]int64, rank)
	}
	strides := node.GetAttrInts("strides", ones())
	dilations := node.GetAttrInts("dilations", ones())
	outPads := node.GetAttrInts("output_padding", zeros())
	if len(strides) != rank {
		return nil, fmt.Errorf("ConvTranspose: strides length %d does not match spatial rank %d", len(strides), rank)
	}
	if len(dilations) != rank {
		return nil, fmt.Errorf("ConvTranspose: dilations length %d does not match spatial rank %d", len(dilations), rank)
	}
	if len(outPads) != rank {
		return nil, fmt.Errorf("ConvTranspose: output_padding length %d does not match spatial rank %d", len(outPads), rank)
	}
	for d := 0; d < rank; d++ {
		if strides[d] <= 0 {
			return nil, fmt.Errorf("ConvTranspose: strides[%d]=%d must be positive", d, strides[d])
		}
		if dilations[d] <= 0 {
			return nil, fmt.Errorf("ConvTranspose: dilations[%d]=%d must be positive", d, dilations[d])
		}
		if outPads[d] < 0 {
			return nil, fmt.Errorf("ConvTranspose: output_padding[%d]=%d must be non-negative", d, outPads[d])
		}
	}
	if ks := node.GetAttrInts("kernel_shape", nil); len(ks) > 0 {
		if len(ks) != rank {
			return nil, fmt.Errorf("ConvTranspose: kernel_shape length %d does not match spatial rank %d", len(ks), rank)
		}
		for d := 0; d < rank; d++ {
			if ks[d] <= 0 {
				return nil, fmt.Errorf("ConvTranspose: kernel_shape[%d]=%d must be positive", d, ks[d])
			}
		}
	}

	var target []int
	if hasOutputShape {
		vals := node.GetAttrInts("output_shape", nil)
		if len(vals) != rank {
			return nil, fmt.Errorf("ConvTranspose: output_shape length %d does not match spatial rank %d", len(vals), rank)
		}
		target = make([]int, rank)
		for d, v := range vals {
			if v <= 0 {
				return nil, fmt.Errorf("ConvTranspose: output_shape[%d]=%d must be positive", d, v)
			}
			target[d] = int(v)
		}
	} else {
		// auto_pad SAME_* 的目标输出为 input_shape * strides。
		target = make([]int, rank)
		for d := 0; d < rank; d++ {
			if xShape[d+2] <= 0 {
				return nil, fmt.Errorf("ConvTranspose: input spatial dim %d is %d; auto_pad SAME requires positive dimensions", d, xShape[d+2])
			}
			target[d] = int(xShape[d+2]) * int(strides[d])
		}
	}

	padBegin := make([]int, rank)
	padEnd := make([]int, rank)
	for d := 0; d < rank; d++ {
		inSize := int(xShape[d+2])
		if inSize < 0 {
			return nil, fmt.Errorf("ConvTranspose: input spatial dim %d is negative", d)
		}
		kernel := int(wShape[d+2])
		if kernel <= 0 {
			return nil, fmt.Errorf("ConvTranspose: weight kernel dim %d is %d; must be positive", d, kernel)
		}
		effK := (kernel-1)*int(dilations[d]) + 1
		total := int(strides[d])*(inSize-1) + int(outPads[d]) + effK - target[d]
		if total < 0 {
			return nil, fmt.Errorf("ConvTranspose: output_shape/auto_pad target %d is not achievable on axis %d (computed padding %d < 0)", target[d], d, total)
		}
		switch autoPad {
		case "SAME_UPPER":
			padBegin[d] = total / 2
			padEnd[d] = total - padBegin[d]
		default:
			// SAME_LOWER 以及 output_shape 自动生成 pads（与 ORT 对齐：多出的 padding 放起始侧）。
			padBegin[d] = total - total/2
			padEnd[d] = total / 2
		}
	}

	attrs := make(map[string]ir.AttrValue, len(node.Attrs)+1)
	for k, v := range node.Attrs {
		attrs[k] = v
	}
	delete(attrs, "auto_pad")
	padVals := make([]int64, 0, 2*rank)
	for _, v := range padBegin {
		padVals = append(padVals, int64(v))
	}
	for _, v := range padEnd {
		padVals = append(padVals, int64(v))
	}
	attrs["pads"] = ir.AttrInts{Value: padVals}
	if _, hasOutPads := node.Attrs["output_padding"]; hasOutPads {
		// ConvTranspose 内核复用 normalizePads 读取 output_padding；对 2D 长度 [h,w] 会按
		// “尾部维”解释。这里按 2*rank 显式展开（前 rank 项为各空间轴值），
		// 让既有内核读到的 outPadH/outPadW/outPad 与 ONNX 属性一致。
		expanded := make([]int64, 2*rank)
		for d := 0; d < rank; d++ {
			expanded[d] = outPads[d]
		}
		attrs["output_padding"] = ir.AttrInts{Value: expanded}
	}
	clone := *node
	clone.Attrs = attrs
	return &clone, nil
}
