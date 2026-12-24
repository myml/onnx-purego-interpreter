package lowering

import (
	"strings"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ops"
)

// newDomainTestRegistry 返回包含全部已注册算子的注册表。
func newDomainTestRegistry() *ops.Registry {
	r := ops.NewRegistry()
	ops.RegisterAll(r)
	return r
}

// TestOpKeyForCanonicalizesDomains 验证 lowering 查表键与 frontend/analysis 使用同一套域归一化规则。
func TestOpKeyForCanonicalizesDomains(t *testing.T) {
	cases := []struct {
		domain, op, want string
	}{
		{"", "Add", "Add"},
		{"ai.onnx", "Add", "Add"},
		{"ai.onnx.ml", "ZipMap", "ai.onnx.ml::ZipMap"},
		{"com.microsoft", "Attention", "com.microsoft::Attention"},
		{"org.example", "Foo", "org.example::Foo"},
	}
	for _, tc := range cases {
		node := &ir.Node{OpType: tc.op, Domain: tc.domain}
		if got := opKeyFor(node); got != tc.want {
			t.Errorf("opKeyFor(domain=%q, op=%q) = %q, want %q", tc.domain, tc.op, got, tc.want)
		}
	}
}

// TestCompileResolvesCanonicalDomains 验证以下四种节点都能在 lowering 阶段找到实现：
// 默认域、显式 "ai.onnx" 别名、ai.onnx.ml 带域算子、com.microsoft 贡献域算子。
func TestCompileResolvesCanonicalDomains(t *testing.T) {
	reg := newDomainTestRegistry()

	compileOne := func(node *ir.Node, inputs []string) error {
		g := &ir.Graph{
			Inputs:       make([]ir.TensorSpec, len(inputs)),
			Outputs:      []ir.TensorSpec{{Name: node.Outputs[0]}},
			Initializers: map[string]*ir.Initializer{},
		}
		for i, name := range inputs {
			g.Inputs[i] = ir.TensorSpec{Name: name}
		}
		_, err := Compile(g, []*ir.Node{node}, reg, nil)
		return err
	}

	if err := compileOne(&ir.Node{Name: "add_alias", OpType: "Add", Domain: "ai.onnx", Inputs: []string{"a", "b"}, Outputs: []string{"c"}}, []string{"a", "b"}); err != nil {
		t.Fatalf("Compile Add with ai.onnx alias: %v", err)
	}
	if err := compileOne(&ir.Node{Name: "zip", OpType: "ZipMap", Domain: "ai.onnx.ml", Inputs: []string{"scores"}, Outputs: []string{"maps"}}, []string{"scores"}); err != nil {
		t.Fatalf("Compile ai.onnx.ml::ZipMap: %v", err)
	}
	if err := compileOne(&ir.Node{Name: "attn", OpType: "Attention", Domain: "com.microsoft", Inputs: []string{"q", "k", "v"}, Outputs: []string{"y"}}, []string{"q", "k", "v"}); err != nil {
		t.Fatalf("Compile com.microsoft::Attention: %v", err)
	}
	if err := compileOne(&ir.Node{Name: "attn_legacy", OpType: "Attention", Domain: "", Inputs: []string{"q", "k", "v"}, Outputs: []string{"y"}}, []string{"q", "k", "v"}); err != nil {
		t.Fatalf("Compile legacy empty-domain Attention: %v", err)
	}
}

// TestCompileRejectsUnknownDomainOp 验证未知域/未知算子仍在 lowering 明确报错，且默认域别名在错误信息中被归一化。
func TestCompileRejectsUnknownDomainOp(t *testing.T) {
	reg := newDomainTestRegistry()
	run := func(node *ir.Node) error {
		g := &ir.Graph{
			Inputs:       []ir.TensorSpec{{Name: "a"}, {Name: "b"}},
			Outputs:      []ir.TensorSpec{{Name: node.Outputs[0]}},
			Initializers: map[string]*ir.Initializer{},
		}
		_, err := Compile(g, []*ir.Node{node}, reg, nil)
		return err
	}
	err := run(&ir.Node{Name: "unknown_domain", OpType: "Attention", Domain: "org.example", Inputs: []string{"a", "b"}, Outputs: []string{"c"}})
	if err == nil || !strings.Contains(err.Error(), `"org.example::Attention"`) {
		t.Fatalf("unknown domain error = %v, want it to mention org.example::Attention", err)
	}
	err = run(&ir.Node{Name: "unknown_op", OpType: "NoSuchOp", Domain: "ai.onnx", Inputs: []string{"a", "b"}, Outputs: []string{"c"}})
	if err == nil {
		t.Fatal("expected error for unknown op")
	}
	if strings.Contains(err.Error(), "ai.onnx::NoSuchOp") {
		t.Fatalf("default domain alias should be canonicalized in error key, got: %v", err)
	}
	if !strings.Contains(err.Error(), `"NoSuchOp"`) {
		t.Fatalf("error should mention NoSuchOp, got: %v", err)
	}
}
