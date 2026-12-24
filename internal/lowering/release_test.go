package lowering

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
)

// TestCompileReleaseSlots 验证按最后使用释放：输入 a 在 Add 后释放；b 仍被 Mul
// 使用，不在 Add 后释放；中间结果 c 在 Mul 后释放；图输出 d 受保护。
func TestCompileReleaseSlots(t *testing.T) {
	reg := newDomainTestRegistry()
	add := &ir.Node{Name: "add", OpType: "Add", Inputs: []string{"a", "b"}, Outputs: []string{"c"}}
	mul := &ir.Node{Name: "mul", OpType: "Mul", Inputs: []string{"c", "b"}, Outputs: []string{"d"}}
	g := &ir.Graph{
		Inputs:  []ir.TensorSpec{{Name: "a"}, {Name: "b"}},
		Outputs: []ir.TensorSpec{{Name: "d"}},
		Nodes:   []*ir.Node{add, mul},
	}
	plan, err := Compile(g, []*ir.Node{add, mul}, reg, nil)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	slot := func(name string) int16 { return int16(plan.SlotByName[name]) }
	has := func(slots []int16, want int16) bool {
		for _, s := range slots {
			if s == want {
				return true
			}
		}
		return false
	}
	if !has(plan.Instructions[0].ReleaseSlots, slot("a")) {
		t.Fatalf("a should be released after Add: %v", plan.Instructions[0].ReleaseSlots)
	}
	if has(plan.Instructions[0].ReleaseSlots, slot("b")) {
		t.Fatalf("b is still used by Mul and must not be released after Add: %v", plan.Instructions[0].ReleaseSlots)
	}
	if !has(plan.Instructions[1].ReleaseSlots, slot("c")) || !has(plan.Instructions[1].ReleaseSlots, slot("b")) {
		t.Fatalf("c and b should be released after Mul: %v", plan.Instructions[1].ReleaseSlots)
	}
	for _, inst := range plan.Instructions {
		if has(inst.ReleaseSlots, slot("d")) {
			t.Fatalf("graph output d must be protected: %v", inst.ReleaseSlots)
		}
	}
}
