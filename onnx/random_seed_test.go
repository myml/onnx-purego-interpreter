package onnx

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ops"
)

// TestRandomNodeSeedDerivation 验证节点序号、运行序号和会话种子都会影响派生种子。
func TestRandomNodeSeedDerivation(t *testing.T) {
	a := deriveRandomSeed(1, 0, 0)
	b := deriveRandomSeed(2, 0, 0)
	c := deriveRandomSeed(1, 1, 0)
	d := deriveRandomSeed(1, 0, 1)
	if a == b || a == c || a == d {
		t.Fatalf("derived seeds should differ: %d %d %d %d", a, b, c, d)
	}
	if a != deriveRandomSeed(1, 0, 0) {
		t.Fatal("derived seed is not deterministic")
	}
}

// TestNodeForExecutionInjectsSeed 验证执行前只给无 seed 的随机节点注入内部种子，且不修改原节点。
func TestNodeForExecutionInjectsSeed(t *testing.T) {
	randomNode := &ir.Node{OpType: "RandomNormalLike", Name: "/r1"}
	explicitNode := &ir.Node{
		OpType: "RandomNormalLike",
		Name:   "/r2",
		Attrs: map[string]ir.AttrValue{
			"seed": ir.AttrFloat{Value: 123},
		},
	}
	m := map[*ir.Node]int{randomNode: 0, explicitNode: 1}
	s := &Session{
		randomBaseSeed: 42,
		randomNodeIDs:  m,
	}
	cp := s.nodeForExecution(randomNode)
	if _, ok := cp.Attrs[ops.EngineRandomSeedAttr]; !ok {
		t.Fatal("random node did not receive engine seed")
	}
	if _, mutated := randomNode.Attrs[ops.EngineRandomSeedAttr]; mutated {
		t.Fatal("original IR node was mutated")
	}
	if _, mutated := randomNode.Attrs["seed"]; mutated {
		t.Fatal("original IR node got a seed attribute")
	}
	if got := s.nodeForExecution(explicitNode); got != explicitNode {
		t.Fatal("explicit seed node should not be cloned or overridden")
	}
}

// TestBeginRunSeedMode 验证固定 seed 模式下 Run 序号保持为 0，默认模式下每次推进。
func TestBeginRunSeedMode(t *testing.T) {
	fixed := &Session{randomFixed: true, randomBaseSeed: 7}
	fixed.beginRun()
	fixed.beginRun()
	if fixed.randomRun != 0 {
		t.Fatalf("fixed seed mode run counter = %d, want 0", fixed.randomRun)
	}
	randomized := &Session{randomBaseSeed: 7}
	randomized.beginRun()
	randomized.beginRun()
	if randomized.randomRun != 2 {
		t.Fatalf("randomized mode run counter = %d, want 2", randomized.randomRun)
	}
}
