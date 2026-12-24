package ir

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/frontend"
)

// TestFromFrontendPropagatesOpsetsToSubgraphs 验证 IR 层对顶层与子图节点
// 都按模型 opset_import 解析版本，并完成默认域别名归一化。
func TestFromFrontendPropagatesOpsetsToSubgraphs(t *testing.T) {
	thenGraph := &frontend.Graph{
		Name: "then",
		Nodes: []*frontend.Node{
			{Name: "then_relu", OpType: "Relu", Domain: "ai.onnx", Inputs: []string{"X"}, Outputs: []string{"S"}},
			{Name: "then_zip", OpType: "ZipMap", Domain: "ai.onnx.ml", Inputs: []string{"S"}, Outputs: []string{"M"}},
		},
	}
	elseGraph := &frontend.Graph{
		Name: "else",
		Nodes: []*frontend.Node{
			{Name: "else_loop", OpType: "Loop", Domain: "", Inputs: []string{"M"}, Outputs: []string{"Y"},
				Attrs: map[string]frontend.AttrValue{
					"body": frontend.AttrGraph{Value: &frontend.Graph{
						Name: "body",
						Nodes: []*frontend.Node{
							{Name: "body_add", OpType: "Add", Domain: "ai.onnx", Inputs: []string{"a", "b"}, Outputs: []string{"c"}},
						},
					}},
				}},
		},
	}
	ifNode := &frontend.Node{
		Name: "if", OpType: "If", Domain: "ai.onnx", Inputs: []string{"cond"}, Outputs: []string{"Y"},
		Attrs: map[string]frontend.AttrValue{
			"then_branch": frontend.AttrGraph{Value: thenGraph},
			"else_branch": frontend.AttrGraph{Value: elseGraph},
		},
	}
	m := &frontend.Model{
		Graph: &frontend.Graph{
			Name: "g",
			Nodes: []*frontend.Node{
				{Name: "top_add", OpType: "Add", Domain: "ai.onnx", Inputs: []string{"A", "B"}, Outputs: []string{"X"}},
				{Name: "custom", OpType: "Foo", Domain: "org.example", Inputs: []string{"X"}, Outputs: []string{"Z"}},
				ifNode,
			},
		},
		Opsets: []frontend.OpsetImport{
			{Domain: "ai.onnx", Version: 18},
			{Domain: "ai.onnx.ml", Version: 3},
			{Domain: "com.microsoft", Version: 1},
		},
	}

	g, err := FromFrontend(m)
	if err != nil {
		t.Fatalf("FromFrontend: %v", err)
	}
	// 模型级 opsets：domain 归一化，com.microsoft 等保留。
	if len(g.Opsets) != 3 {
		t.Fatalf("graph opsets: got %d, want 3: %+v", len(g.Opsets), g.Opsets)
	}
	for i, want := range []OpsetImport{{Domain: "", Version: 18}, {Domain: "ai.onnx.ml", Version: 3}, {Domain: "com.microsoft", Version: 1}} {
		if g.Opsets[i] != want {
			t.Fatalf("graph opsets[%d] = %+v, want %+v", i, g.Opsets[i], want)
		}
	}
	// OpsetVersion 查询：别名归一化；缺失返回 UnknownOpset(-1)。
	if got := g.OpsetVersion("ai.onnx"); got != 18 {
		t.Fatalf("OpsetVersion(ai.onnx) = %d, want 18", got)
	}
	if got := g.OpsetVersion(""); got != 18 {
		t.Fatalf("OpsetVersion(\"\") = %d, want 18", got)
	}
	if got := g.OpsetVersion("ai.onnx.ml"); got != 3 {
		t.Fatalf("OpsetVersion(ai.onnx.ml) = %d, want 3", got)
	}
	if got := g.OpsetVersion("com.microsoft"); got != 1 {
		t.Fatalf("OpsetVersion(com.microsoft) = %d, want 1", got)
	}
	if got := g.OpsetVersion("org.example"); got != UnknownOpset {
		t.Fatalf("OpsetVersion(org.example) = %d, want %d", got, UnknownOpset)
	}

	// 顶层节点。
	if g.Nodes[0].Domain != "" {
		t.Fatalf("top_add domain = %q, want \"\" after normalization", g.Nodes[0].Domain)
	}
	if g.Nodes[0].OpsetVersion != 18 {
		t.Fatalf("top_add opset = %d, want 18", g.Nodes[0].OpsetVersion)
	}
	if g.Nodes[1].OpsetVersion != UnknownOpset {
		t.Fatalf("custom-domain node opset = %d, want UnknownOpset(%d)", g.Nodes[1].OpsetVersion, UnknownOpset)
	}
	if g.Nodes[2].Domain != "" || g.Nodes[2].OpsetVersion != 18 {
		t.Fatalf("If node domain/opset = %q/%d, want \"\"/18", g.Nodes[2].Domain, g.Nodes[2].OpsetVersion)
	}

	// 子图节点：应继承模型 opset 18（旧实现这里全部为 0）。
	thenAttr, ok := g.Nodes[2].Attrs["then_branch"].(*AttrGraph)
	if !ok || thenAttr.Value == nil {
		t.Fatal("then_branch missing or wrong type")
	}
	thenG := thenAttr.Value
	if len(thenG.Opsets) != 3 || thenG.Opsets[0].Version != 18 {
		t.Fatalf("then_branch opsets = %+v, want inherited model opsets", thenG.Opsets)
	}
	if thenG.Nodes[0].Domain != "" || thenG.Nodes[0].OpsetVersion != 18 {
		t.Fatalf("then_relu domain/opset = %q/%d, want \"\"/18", thenG.Nodes[0].Domain, thenG.Nodes[0].OpsetVersion)
	}
	if thenG.Nodes[1].Domain != "ai.onnx.ml" || thenG.Nodes[1].OpsetVersion != 3 {
		t.Fatalf("then_zip domain/opset = %q/%d, want ai.onnx.ml/3", thenG.Nodes[1].Domain, thenG.Nodes[1].OpsetVersion)
	}

	elseAttr, ok := g.Nodes[2].Attrs["else_branch"].(*AttrGraph)
	if !ok || elseAttr.Value == nil {
		t.Fatal("else_branch missing or wrong type")
	}
	elseG := elseAttr.Value
	loopNode := elseG.Nodes[0]
	if loopNode.OpsetVersion != 18 {
		t.Fatalf("else Loop opset = %d, want 18", loopNode.OpsetVersion)
	}
	bodyAttr, ok := loopNode.Attrs["body"].(*AttrGraph)
	if !ok || bodyAttr.Value == nil {
		t.Fatal("Loop body missing or wrong type")
	}
	bodyG := bodyAttr.Value
	if len(bodyG.Nodes) != 1 || bodyG.Nodes[0].Domain != "" || bodyG.Nodes[0].OpsetVersion != 18 {
		t.Fatalf("nested body node = %+v, want default-domain opset 18", bodyG.Nodes)
	}
}

// TestFromFrontendMissingOpsetUsesUnknown 验证缺少 domain 导入时节点版本为 UnknownOpset(-1)，
// 而不是旧实现的 0（0 会让 kernel 误以为可按 opset 18 语义处理）。
func TestFromFrontendMissingOpsetUsesUnknown(t *testing.T) {
	m := &frontend.Model{
		Graph: &frontend.Graph{
			Name: "g",
			Nodes: []*frontend.Node{
				{Name: "relu", OpType: "Relu", Domain: "", Inputs: []string{"X"}, Outputs: []string{"Y"}},
			},
		},
		// 只导入 ai.onnx.ml，缺默认域。
		Opsets: []frontend.OpsetImport{{Domain: "ai.onnx.ml", Version: 3}},
	}
	g, err := FromFrontend(m)
	if err != nil {
		t.Fatalf("FromFrontend: %v", err)
	}
	if got := g.Nodes[0].OpsetVersion; got != UnknownOpset {
		t.Fatalf("node opset = %d, want UnknownOpset(%d)", got, UnknownOpset)
	}
	if got := g.OpsetVersion(""); got != UnknownOpset {
		t.Fatalf("OpsetVersion(\"\") = %d, want UnknownOpset(%d)", got, UnknownOpset)
	}
}

// TestFromFrontendNilInputs 验证 nil 输入的防御性错误。
func TestFromFrontendNilInputs(t *testing.T) {
	if _, err := FromFrontend(nil); err == nil {
		t.Fatal("FromFrontend(nil) expected error")
	}
	if _, err := FromFrontend(&frontend.Model{}); err == nil {
		t.Fatal("FromFrontend(model without graph) expected error")
	}
}

// TestCanonicalHelpers 固定 IR 层 domain/opsets 归一化行为。
func TestCanonicalHelpers(t *testing.T) {
	if got := CanonicalDomain("ai.onnx"); got != "" {
		t.Fatalf("CanonicalDomain(ai.onnx) = %q, want \"\"", got)
	}
	if got := CanonicalDomain("ai.onnx.ml"); got != "ai.onnx.ml" {
		t.Fatalf("CanonicalDomain(ai.onnx.ml) = %q, want ai.onnx.ml", got)
	}
	in := []OpsetImport{{Domain: "ai.onnx", Version: 18}, {Domain: "ai.onnx.ml", Version: 3}}
	out := CanonicalOpsets(in)
	if out[0].Domain != "" || out[1].Domain != "ai.onnx.ml" {
		t.Fatalf("CanonicalOpsets = %+v", out)
	}
	if in[0].Domain != "ai.onnx" {
		t.Fatal("CanonicalOpsets must not mutate input slice")
	}
}
