package optimize

import "github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"

// eliminateNoopCast removes Cast nodes whose source and target element types are
// statically identical, plus single-input Concat nodes (identity).
// 这些清理只做静态类型已知且无歧义的场景；类型未知的 Cast 一律保留，避免误删。
func eliminateNoopCast(g *ir.Graph) {
	isGraphOutput := make(map[string]bool, len(g.Outputs))
	for _, out := range g.Outputs {
		isGraphOutput[out.Name] = true
	}
	for {
		producer := producerMap(g)
		memo := make(map[string]ir.DataType)
		visiting := make(map[string]bool)
		var typeOf func(string) ir.DataType
		typeOf = func(name string) ir.DataType {
			if name == "" {
				return ir.DataTypeUndefined
			}
			if t, ok := memo[name]; ok {
				return t
			}
			if visiting[name] {
				return ir.DataTypeUndefined
			}
			visiting[name] = true
			defer delete(visiting, name)
			t := inferNoopType(g, producer, name, typeOf)
			memo[name] = t
			return t
		}
		changed := false
		for _, n := range g.Nodes {
			if len(n.Outputs) != 1 || isGraphOutput[n.Outputs[0]] {
				continue
			}
			switch n.OpType {
			case "Cast":
				if len(n.Inputs) != 1 {
					continue
				}
				to := ir.DataType(n.GetAttrInt("to", 0))
				if to == ir.DataTypeUndefined {
					continue
				}
				if typeOf(n.Inputs[0]) != to {
					continue
				}
			case "Concat":
				if len(n.Inputs) != 1 {
					continue
				}
			default:
				continue
			}
			replaceValue(g, n.Outputs[0], n.Inputs[0])
			removeNodes(g, []*ir.Node{n})
			changed = true
			break
		}
		if !changed {
			return
		}
	}
}

// inferNoopType returns a conservative static element type for name.
// 只覆盖常见、类型确定的算子；未知情况返回 Undefined（Cast 清理会保留节点）。
func inferNoopType(g *ir.Graph, producer map[string]*ir.Node, name string, typeOf func(string) ir.DataType) ir.DataType {
	for _, in := range g.Inputs {
		if in.Name == name {
			return in.DType
		}
	}
	if init := g.Initializers[name]; init != nil {
		return init.DType
	}
	n := producer[name]
	if n == nil || len(n.Outputs) == 0 {
		return ir.DataTypeUndefined
	}
	switch n.OpType {
	case "Constant":
		if t := n.GetAttrTensor("value"); t != nil {
			return t.DType
		}
		if _, ok := n.Attrs["value_float"]; ok {
			return ir.DataTypeFloat
		}
		if _, ok := n.Attrs["value_floats"]; ok {
			return ir.DataTypeFloat
		}
		if _, ok := n.Attrs["value_int"]; ok {
			return ir.DataTypeInt64
		}
		if _, ok := n.Attrs["value_ints"]; ok {
			return ir.DataTypeInt64
		}
		return ir.DataTypeUndefined
	case "ConstantOfShape":
		if t := n.GetAttrTensor("value"); t != nil {
			return t.DType
		}
		return ir.DataTypeFloat
	case "Cast":
		return ir.DataType(n.GetAttrInt("to", 0))
	case "CastLike":
		if len(n.Inputs) > 1 {
			return typeOf(n.Inputs[1])
		}
		return ir.DataTypeUndefined
	case "Shape", "Size", "ArgMax", "ArgMin", "NonZero", "TopK":
		if n.OpType == "TopK" && name == n.Outputs[0] && len(n.Inputs) > 0 {
			return typeOf(n.Inputs[0])
		}
		return ir.DataTypeInt64
	case "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
		"And", "Or", "Not", "Xor", "IsNaN", "IsInf":
		return ir.DataTypeBool
	case "Where":
		if len(n.Inputs) > 1 {
			return typeOf(n.Inputs[1])
		}
		return ir.DataTypeUndefined
	case "Dropout":
		if len(n.Outputs) > 1 && name == n.Outputs[1] {
			return ir.DataTypeBool
		}
		if len(n.Inputs) > 0 {
			return typeOf(n.Inputs[0])
		}
		return ir.DataTypeUndefined
	case "LayerNormalization":
		if len(n.Outputs) > 1 && name != n.Outputs[0] {
			return ir.DataType(n.GetAttrInt("stash_type", int64(ir.DataTypeFloat)))
		}
		if len(n.Inputs) > 0 {
			return typeOf(n.Inputs[0])
		}
		return ir.DataTypeUndefined
	case "MatMulInteger":
		return ir.DataTypeInt32
	case "Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten",
		"Slice", "Gather", "GatherElements", "GatherND", "Concat", "Split",
		"Pad", "Tile", "Expand", "Resize", "Upsample",
		"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Clip", "Erf",
		"Relu", "LeakyRelu", "Sigmoid", "Tanh", "Softmax", "LogSoftmax",
		"Sqrt", "Exp", "Log", "Neg", "Abs", "Sin", "Cos",
		"Conv", "ConvTranspose", "FusedConv", "MatMul", "Gemm", "FusedMatMul",
		"FusedAffine", "BatchNormalization", "InstanceNormalization",
		"GroupNormalization", "MaxPool", "AveragePool", "GlobalAveragePool":
		if len(n.Inputs) > 0 {
			return typeOf(n.Inputs[0])
		}
		return ir.DataTypeUndefined
	}
	return ir.DataTypeUndefined
}
