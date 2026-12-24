package ir

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/frontend"
)

// FromFrontend lowers the protobuf-free frontend model into the canonical IR.
// 顶层图与 If/Loop/Scan 子图共享模型级 opset_import；归一化 domain 后，
// 每个节点（含子图内节点）都会根据其 domain 得到对应的 OpsetVersion；
// 模型缺少该 domain 的导入时写入 UnknownOpset(-1)，由 analysis 层决定是否致命。
func FromFrontend(m *frontend.Model) (*Graph, error) {
	if m == nil {
		return nil, fmt.Errorf("ir: nil frontend model")
	}
	opsets := CanonicalOpsets(convertFrontendOpsets(m.Opsets))
	return graphFromFrontend(m.Graph, opsets)
}

// graphFromFrontend 递归转换 frontend 图，并把模型级 opsets 原样传给子图。
// ONNX 子图没有自己的 opset_import，语义上继承父模型；因此不能像旧实现那样
// 用空 opset 列表重新构造子图 model（那会让子图节点全部丢失版本信息）。
func graphFromFrontend(fg *frontend.Graph, opsets []OpsetImport) (*Graph, error) {
	if fg == nil {
		return nil, fmt.Errorf("ir: nil frontend graph")
	}
	g := &Graph{
		Name:         fg.Name,
		Initializers: make(map[string]*Initializer, len(fg.Initializers)),
		Opsets:       append([]OpsetImport(nil), opsets...),
	}
	for _, inp := range fg.Inputs {
		g.Inputs = append(g.Inputs, TensorSpec{
			Name:  inp.Name,
			DType: DataType(inp.DType),
			Shape: Shape(inp.Shape),
		})
	}
	for _, out := range fg.Outputs {
		g.Outputs = append(g.Outputs, TensorSpec{
			Name:  out.Name,
			DType: DataType(out.DType),
			Shape: Shape(out.Shape),
		})
	}
	for name, init := range fg.Initializers {
		g.Initializers[name] = convertInitializer(init)
	}
	for _, node := range fg.Nodes {
		domain := CanonicalDomain(node.Domain)
		cn := &Node{
			OpType:       node.OpType,
			Name:         node.Name,
			Domain:       domain,
			OpsetVersion: g.OpsetVersion(domain),
			Inputs:       append([]string(nil), node.Inputs...),
			Outputs:      append([]string(nil), node.Outputs...),
			Attrs:        make(map[string]AttrValue, len(node.Attrs)),
		}
		for name, attr := range node.Attrs {
			converted, err := convertAttrValue(attr, opsets)
			if err != nil {
				return nil, fmt.Errorf("ir: node %q (%s) attribute %q: %w", node.Name, node.OpType, name, err)
			}
			cn.Attrs[name] = converted
		}
		g.Nodes = append(g.Nodes, cn)
	}
	return g, nil
}

func convertFrontendOpsets(opsets []frontend.OpsetImport) []OpsetImport {
	if len(opsets) == 0 {
		return nil
	}
	out := make([]OpsetImport, len(opsets))
	for i, oi := range opsets {
		out[i] = OpsetImport{Domain: oi.Domain, Version: oi.Version}
	}
	return out
}

func convertInitializer(init *frontend.Initializer) *Initializer {
	return &Initializer{
		Name:       init.Name,
		DType:      DataType(init.DType),
		Shape:      Shape(init.Shape),
		RawData:    append([]byte(nil), init.RawData...),
		FloatData:  append([]float32(nil), init.FloatData...),
		Int32Data:  append([]int32(nil), init.Int32Data...),
		Int64Data:  append([]int64(nil), init.Int64Data...),
		DoubleData: append([]float64(nil), init.DoubleData...),
	}
}

// convertAttrValue 转换属性值；GRAPH 属性会递归转换子图并继承同一组模型 opsets。
func convertAttrValue(attr frontend.AttrValue, opsets []OpsetImport) (AttrValue, error) {
	switch a := attr.(type) {
	case frontend.AttrInt:
		return AttrInt{Value: a.Value}, nil
	case frontend.AttrFloat:
		return AttrFloat{Value: a.Value}, nil
	case frontend.AttrString:
		return AttrString{Value: a.Value}, nil
	case frontend.AttrInts:
		return AttrInts{Value: append([]int64(nil), a.Value...)}, nil
	case frontend.AttrStrings:
		return AttrStrings{Value: append([]string(nil), a.Value...)}, nil
	case frontend.AttrFloats:
		return AttrFloats{Value: append([]float32(nil), a.Value...)}, nil
	case frontend.AttrTensor:
		if a.Value == nil {
			return AttrTensor{}, nil
		}
		return AttrTensor{Value: convertInitializer(a.Value)}, nil
	case frontend.AttrGraph:
		if a.Value == nil {
			return &AttrGraph{}, nil
		}
		subGraph, err := graphFromFrontend(a.Value, opsets)
		if err != nil {
			return nil, fmt.Errorf("subgraph: %w", err)
		}
		return &AttrGraph{Value: subGraph}, nil
	default:
		return AttrString{}, nil
	}
}
