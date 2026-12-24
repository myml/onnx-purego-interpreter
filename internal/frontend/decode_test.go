package frontend

import (
	"testing"

	onnxpb "github.com/Kazuhito00/onnx-purego-interpreter/internal/onnxpb"
)

// TestBuildNormalizesDomains 验证解码阶段把默认域别名 "ai.onnx" 归一化为空串，
// 且该归一化递归作用于 If/Loop/Scan 子图节点，同时保留其他自定义域。
func TestBuildNormalizesDomains(t *testing.T) {
	subGraph := func(name string) *onnxpb.GraphProto {
		return &onnxpb.GraphProto{
			Name: name,
			Node: []*onnxpb.NodeProto{
				{Name: name + "_relu", OpType: "Relu", Domain: "ai.onnx", Input: []string{"X"}, Output: []string{"S"}},
				{Name: name + "_zip", OpType: "ZipMap", Domain: "ai.onnx.ml", Input: []string{"S"}, Output: []string{"M"}},
			},
			Output: []*onnxpb.ValueInfoProto{{Name: "S"}, {Name: "M"}},
		}
	}
	ifNode := &onnxpb.NodeProto{
		Name: "if", OpType: "If", Domain: "ai.onnx",
		Input: []string{"cond"}, Output: []string{"Y"},
		Attribute: []*onnxpb.AttributeProto{
			{Name: "then_branch", Type: onnxpb.AttributeProto_GRAPH, G: subGraph("then")},
			{Name: "else_branch", Type: onnxpb.AttributeProto_GRAPH, G: subGraph("else")},
		},
	}
	model := &onnxpb.ModelProto{
		IrVersion: 8,
		Graph: &onnxpb.GraphProto{
			Name: "g",
			Node: []*onnxpb.NodeProto{
				{Name: "top_add", OpType: "Add", Domain: "ai.onnx", Input: []string{"A", "B"}, Output: []string{"X"}},
				ifNode,
			},
		},
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: "ai.onnx", Version: 18},
			{Domain: "ai.onnx.ml", Version: 3},
			{Domain: "com.microsoft", Version: 1},
		},
	}

	m, err := Build(model)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if len(m.Opsets) != 3 {
		t.Fatalf("opsets: got %d entries, want 3: %+v", len(m.Opsets), m.Opsets)
	}
	wantOpsets := []OpsetImport{
		{Domain: "", Version: 18},
		{Domain: "ai.onnx.ml", Version: 3},
		{Domain: "com.microsoft", Version: 1},
	}
	for i, want := range wantOpsets {
		if m.Opsets[i] != want {
			t.Fatalf("opsets[%d] = %+v, want %+v", i, m.Opsets[i], want)
		}
	}
	if got := m.Graph.Nodes[0].Domain; got != "" {
		t.Fatalf("top-level ai.onnx node domain = %q, want empty canonical default domain", got)
	}
	if got := m.Graph.Nodes[1].Domain; got != "" {
		t.Fatalf("If node domain = %q, want empty canonical default domain", got)
	}

	// 检查两个分支子图内的节点 domain 都已归一化，且 ai.onnx.ml 保持不变。
	for _, branch := range []string{"then_branch", "else_branch"} {
		attr, ok := m.Graph.Nodes[1].Attrs[branch].(AttrGraph)
		if !ok || attr.Value == nil {
			t.Fatalf("%s: missing graph attribute", branch)
		}
		sub := attr.Value
		if len(sub.Nodes) != 2 {
			t.Fatalf("%s: got %d nodes, want 2", branch, len(sub.Nodes))
		}
		if sub.Nodes[0].Domain != "" {
			t.Fatalf("%s: ai.onnx node domain = %q, want empty", branch, sub.Nodes[0].Domain)
		}
		if sub.Nodes[1].Domain != "ai.onnx.ml" {
			t.Fatalf("%s: ai.onnx.ml node domain = %q, want ai.onnx.ml", branch, sub.Nodes[1].Domain)
		}
	}
}

// TestBuildPreservesDuplicateAliasOpsets 验证 "" 与 "ai.onnx" 同时导入时
// 归一化后仍保留两条记录（都变成 ""），由 analysis 层判定重复/冲突，而不是在解码阶段悄悄合并。
func TestBuildPreservesDuplicateAliasOpsets(t *testing.T) {
	model := &onnxpb.ModelProto{
		IrVersion: 8,
		Graph: &onnxpb.GraphProto{
			Name: "g",
			Node: []*onnxpb.NodeProto{{Name: "r", OpType: "Relu", Input: []string{"X"}, Output: []string{"Y"}}},
		},
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: "", Version: 18},
			{Domain: "ai.onnx", Version: 18},
		},
	}
	m, err := Build(model)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if len(m.Opsets) != 2 {
		t.Fatalf("got %d opsets, want 2 (aliases preserved for analysis): %+v", len(m.Opsets), m.Opsets)
	}
	for i, oi := range m.Opsets {
		if oi.Domain != "" || oi.Version != 18 {
			t.Fatalf("opsets[%d] = %+v, want {Domain:\"\", Version:18}", i, oi)
		}
	}
}

// TestCanonicalDomain 固定默认域别名的归一化规则。
func TestCanonicalDomain(t *testing.T) {
	cases := map[string]string{
		"":              "",
		"ai.onnx":       "",
		"ai.onnx.ml":    "ai.onnx.ml",
		"com.microsoft": "com.microsoft",
		"org.example":   "org.example",
	}
	for in, want := range cases {
		if got := CanonicalDomain(in); got != want {
			t.Errorf("CanonicalDomain(%q) = %q, want %q", in, got, want)
		}
	}
}
