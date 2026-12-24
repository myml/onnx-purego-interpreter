package optimize

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
)

// TestEliminateNoopCast 验证同类型 Cast、单输入 Concat 的清理，以及异类型/图输出/
// 类型未知 Cast 的保留。
func TestEliminateNoopCast(t *testing.T) {
	t.Run("int64_same_type_cast", func(t *testing.T) {
		cast := &ir.Node{OpType: "Cast", Inputs: []string{"x"}, Outputs: []string{"y"}, Attrs: map[string]ir.AttrValue{"to": ir.AttrInt{Value: 7}}}
		use := &ir.Node{OpType: "Add", Inputs: []string{"y", "x"}, Outputs: []string{"out"}, Attrs: map[string]ir.AttrValue{}}
		g := &ir.Graph{Nodes: []*ir.Node{cast, use}, Outputs: []ir.TensorSpec{{Name: "out"}}, Initializers: map[string]*ir.Initializer{
			"x": {DType: ir.DataTypeInt64, Shape: ir.Shape{1}, Int64Data: []int64{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 1 || g.Nodes[0] != use || use.Inputs[0] != "x" {
			t.Fatalf("noop int64 cast not removed: %#v", g.Nodes)
		}
	})

	t.Run("bool_same_type_cast", func(t *testing.T) {
		equal := &ir.Node{OpType: "Equal", Inputs: []string{"a", "b"}, Outputs: []string{"eq"}, Attrs: map[string]ir.AttrValue{}}
		cast := &ir.Node{OpType: "Cast", Inputs: []string{"eq"}, Outputs: []string{"eqb"}, Attrs: map[string]ir.AttrValue{"to": ir.AttrInt{Value: 9}}}
		not := &ir.Node{OpType: "Not", Inputs: []string{"eqb"}, Outputs: []string{"out"}, Attrs: map[string]ir.AttrValue{}}
		g := &ir.Graph{Nodes: []*ir.Node{equal, cast, not}, Outputs: []ir.TensorSpec{{Name: "out"}}, Initializers: map[string]*ir.Initializer{
			"a": {DType: ir.DataTypeInt64, Shape: ir.Shape{1}, Int64Data: []int64{1}},
			"b": {DType: ir.DataTypeInt64, Shape: ir.Shape{1}, Int64Data: []int64{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 2 || not.Inputs[0] != "eq" {
			t.Fatalf("noop bool cast not removed: %#v", g.Nodes)
		}
	})

	t.Run("different_type_cast_kept", func(t *testing.T) {
		cast := &ir.Node{OpType: "Cast", Inputs: []string{"x"}, Outputs: []string{"y"}, Attrs: map[string]ir.AttrValue{"to": ir.AttrInt{Value: 7}}}
		use := &ir.Node{OpType: "Add", Inputs: []string{"y", "x"}, Outputs: []string{"out"}, Attrs: map[string]ir.AttrValue{}}
		g := &ir.Graph{Nodes: []*ir.Node{cast, use}, Outputs: []ir.TensorSpec{{Name: "out"}}, Initializers: map[string]*ir.Initializer{
			"x": {DType: ir.DataTypeFloat, Shape: ir.Shape{1}, FloatData: []float32{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 2 {
			t.Fatalf("float->int64 cast wrongly removed: %#v", g.Nodes)
		}
	})

	t.Run("unknown_type_cast_kept", func(t *testing.T) {
		producer := &ir.Node{OpType: "SomeUnknownOp", Inputs: []string{"x"}, Outputs: []string{"u"}, Attrs: map[string]ir.AttrValue{}}
		cast := &ir.Node{OpType: "Cast", Inputs: []string{"u"}, Outputs: []string{"y"}, Attrs: map[string]ir.AttrValue{"to": ir.AttrInt{Value: 7}}}
		use := &ir.Node{OpType: "Add", Inputs: []string{"y", "y"}, Outputs: []string{"out"}, Attrs: map[string]ir.AttrValue{}}
		g := &ir.Graph{Nodes: []*ir.Node{producer, cast, use}, Outputs: []ir.TensorSpec{{Name: "out"}}, Initializers: map[string]*ir.Initializer{
			"x": {DType: ir.DataTypeInt64, Shape: ir.Shape{1}, Int64Data: []int64{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 3 {
			t.Fatalf("unknown-type cast wrongly removed: %#v", g.Nodes)
		}
	})

	t.Run("graph_output_cast_kept", func(t *testing.T) {
		cast := &ir.Node{OpType: "Cast", Inputs: []string{"x"}, Outputs: []string{"y"}, Attrs: map[string]ir.AttrValue{"to": ir.AttrInt{Value: 7}}}
		g := &ir.Graph{Nodes: []*ir.Node{cast}, Outputs: []ir.TensorSpec{{Name: "y"}}, Initializers: map[string]*ir.Initializer{
			"x": {DType: ir.DataTypeInt64, Shape: ir.Shape{1}, Int64Data: []int64{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 1 || g.Outputs[0].Name != "y" {
			t.Fatalf("graph-output cast wrongly removed: nodes=%#v outputs=%#v", g.Nodes, g.Outputs)
		}
	})

	t.Run("single_input_concat", func(t *testing.T) {
		concat := &ir.Node{OpType: "Concat", Inputs: []string{"x"}, Outputs: []string{"y"}, Attrs: map[string]ir.AttrValue{"axis": ir.AttrInt{Value: 0}}}
		use := &ir.Node{OpType: "Relu", Inputs: []string{"y"}, Outputs: []string{"out"}, Attrs: map[string]ir.AttrValue{}}
		g := &ir.Graph{Nodes: []*ir.Node{concat, use}, Outputs: []ir.TensorSpec{{Name: "out"}}, Initializers: map[string]*ir.Initializer{
			"x": {DType: ir.DataTypeFloat, Shape: ir.Shape{1}, FloatData: []float32{1}},
		}}
		eliminateNoopCast(g)
		if len(g.Nodes) != 1 || use.Inputs[0] != "x" {
			t.Fatalf("single-input concat not removed: %#v", g.Nodes)
		}
	})
}
