package onnx

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestRandomSessionSeed 验证会话级随机种子行为：
//   - WithRandomSeed 下同一 Session 多次 Run 的随机节点逐位可复现；
//   - 不同会话 seed 会改变无 seed 节点，但不改变模型自带 seed 的节点；
//   - 同一会话内多个无 seed 节点不会共用同一条随机流；
//   - 默认随机 Session 的每次 Run 会变化，显式 seed 节点仍固定。
func TestRandomSessionSeed(t *testing.T) {
	modelPath := filepath.Join(testdataDir, "random", "session", "model.onnx")
	raw, err := os.ReadFile(modelPath)
	if err != nil {
		if os.IsNotExist(err) {
			t.Skipf("随机测试模型未生成: %s", modelPath)
		}
		t.Fatal(err)
	}
	input := tensor.NewDense[float32](tensor.Shape{1, 4}, []float32{1, 2, 3, 4})

	run := func(s *Session) map[string][]float32 {
		t.Helper()
		out, err := s.RunWithNames(Input("X", input))
		if err != nil {
			t.Fatal(err)
		}
		res := make(map[string][]float32, len(out))
		for k, v := range out {
			d, ok := v.(*tensor.Dense[float32])
			if !ok {
				t.Fatalf("output %s: got %T, want *tensor.Dense[float32]", k, v)
			}
			res[k] = append([]float32(nil), d.Data()...)
		}
		return res
	}
	equal := func(name string, a, b []float32) bool {
		t.Helper()
		if len(a) != len(b) {
			t.Fatalf("%s length mismatch: %d vs %d", name, len(a), len(b))
		}
		for i := range a {
			if a[i] != b[i] {
				return false
			}
		}
		return true
	}
	names := []string{"explicit", "implicit_a", "implicit_b"}

	s42, err := NewSessionWithOptions(raw, WithRandomSeed(42))
	if err != nil {
		t.Fatal(err)
	}
	first42 := run(s42)
	second42 := run(s42)
	for _, n := range names {
		if !equal(n, first42[n], second42[n]) {
			t.Fatalf("WithRandomSeed(42) output %s changed between runs", n)
		}
	}
	if equal("implicit_a", first42["implicit_a"], first42["implicit_b"]) {
		t.Fatal("two unseeded random nodes in one run produced identical output")
	}

	s43, err := NewSessionWithOptions(raw, WithRandomSeed(43))
	if err != nil {
		t.Fatal(err)
	}
	first43 := run(s43)
	if !equal("explicit", first42["explicit"], first43["explicit"]) {
		t.Fatal("explicit-seed node changed across session seeds")
	}
	if equal("implicit_a", first42["implicit_a"], first43["implicit_a"]) {
		t.Fatal("unseeded node did not change with session seed")
	}

	// 默认模式：每次 Run 的无 seed 节点应变化，而模型显式 seed 节点保持固定。
	defaultSess, err := NewSession(raw)
	if err != nil {
		t.Fatal(err)
	}
	d1 := run(defaultSess)
	d2 := run(defaultSess)
	if !equal("explicit", d1["explicit"], d2["explicit"]) {
		t.Fatal("explicit seed node changed between default runs")
	}
	if equal("implicit_a", d1["implicit_a"], d2["implicit_a"]) {
		t.Fatal("unseeded node did not change between default runs")
	}

	// RunDebug 走另一条执行路径，也应遵守固定 seed 的可复现性。
	debugSess, err := NewSessionWithOptions(raw, WithRandomSeed(42))
	if err != nil {
		t.Fatal(err)
	}
	dbg1, err := debugSess.RunDebug(Input("X", input))
	if err != nil {
		t.Fatal(err)
	}
	dbg2, err := debugSess.RunDebug(Input("X", input))
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		a := dbg1[n].(*tensor.Dense[float32]).Data()
		b := dbg2[n].(*tensor.Dense[float32]).Data()
		if !equal(n, a, b) {
			t.Fatalf("RunDebug output %s changed between runs with fixed seed", n)
		}
	}
}
