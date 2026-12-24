package analysis

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
)

// TestInferSplitShapesAndValidation 验证 Split 输出形状推导与静态校验：
// 常量 split 输入/属性、num_outputs（含 n>axisSize 的 0 块行为）、动态输入回退。
func TestInferSplitShapesAndValidation(t *testing.T) {
	inputs := func(shape ir.Shape) []valueInfo {
		return []valueInfo{{dtype: ir.DataTypeFloat, shape: shape}}
	}
	splitGraph := func(vals ...int64) *ir.Graph {
		return &ir.Graph{Initializers: map[string]*ir.Initializer{
			"split": {Name: "split", DType: ir.DataTypeInt64, Shape: ir.Shape{int64(len(vals))}, Int64Data: vals},
		}}
	}
	node := func(version int64, nOut int, inputs []string, attrs map[string]ir.AttrValue) *ir.Node {
		outs := make([]string, nOut)
		for i := range outs {
			outs[i] = string(rune('a' + i))
		}
		if attrs == nil {
			attrs = map[string]ir.AttrValue{}
		}
		if _, ok := attrs["axis"]; !ok {
			attrs["axis"] = ir.AttrInt{Value: 0}
		}
		return &ir.Node{OpType: "Split", OpsetVersion: version, Inputs: inputs, Outputs: outs, Attrs: attrs}
	}
	shapes := func(outs []valueInfo) []ir.Shape {
		got := make([]ir.Shape, len(outs))
		for i := range outs {
			got[i] = outs[i].shape
		}
		return got
	}

	t.Run("const_split_input", func(t *testing.T) {
		n := node(18, 3, []string{"x", "split"}, nil)
		got, err := inferSplit(splitGraph(3, 3, 1), n, inputs(ir.Shape{7}))
		if err != nil {
			t.Fatalf("inferSplit: %v", err)
		}
		want := []ir.Shape{{3}, {3}, {1}}
		if !reflect.DeepEqual(shapes(got), want) {
			t.Fatalf("shapes = %v, want %v", shapes(got), want)
		}
		for i := range got {
			if got[i].dtype != ir.DataTypeFloat {
				t.Fatalf("out[%d].dtype = %v, want float", i, got[i].dtype)
			}
		}
	})

	t.Run("split_attribute_old_version", func(t *testing.T) {
		n := node(11, 3, []string{"x"}, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{1, 2, 3}}})
		got, err := inferSplit(&ir.Graph{}, n, inputs(ir.Shape{6}))
		if err != nil {
			t.Fatalf("inferSplit: %v", err)
		}
		want := []ir.Shape{{1}, {2}, {3}}
		if !reflect.DeepEqual(shapes(got), want) {
			t.Fatalf("shapes = %v, want %v", shapes(got), want)
		}
	})

	t.Run("num_outputs_uneven", func(t *testing.T) {
		n := node(18, 3, []string{"x"}, map[string]ir.AttrValue{"num_outputs": ir.AttrInt{Value: 3}})
		got, err := inferSplit(&ir.Graph{}, n, inputs(ir.Shape{7}))
		if err != nil {
			t.Fatalf("inferSplit: %v", err)
		}
		want := []ir.Shape{{3}, {3}, {1}}
		if !reflect.DeepEqual(shapes(got), want) {
			t.Fatalf("shapes = %v, want %v", shapes(got), want)
		}
	})

	t.Run("num_outputs_exceeds_axis_size", func(t *testing.T) {
		cases := []struct {
			name  string
			shape ir.Shape
			nOut  int
			want  []ir.Shape
		}{
			{"2_into_4", ir.Shape{2}, 4, []ir.Shape{{1}, {1}, {0}, {0}}},
			{"1_into_3", ir.Shape{1}, 3, []ir.Shape{{1}, {0}, {0}}},
			{"3_into_5", ir.Shape{3}, 5, []ir.Shape{{1}, {1}, {1}, {0}, {0}}},
			{"0_into_2", ir.Shape{0}, 2, []ir.Shape{{0}, {0}}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				n := node(18, tc.nOut, []string{"x"}, map[string]ir.AttrValue{"num_outputs": ir.AttrInt{Value: int64(tc.nOut)}})
				got, err := inferSplit(&ir.Graph{}, n, inputs(tc.shape))
				if err != nil {
					t.Fatalf("inferSplit: %v", err)
				}
				if !reflect.DeepEqual(shapes(got), tc.want) {
					t.Fatalf("shapes = %v, want %v", shapes(got), tc.want)
				}
			})
		}
	})

	t.Run("negative_axis", func(t *testing.T) {
		n := node(18, 2, []string{"x", "split"}, map[string]ir.AttrValue{"axis": ir.AttrInt{Value: -1}})
		got, err := inferSplit(splitGraph(2, 3), n, inputs(ir.Shape{2, 5}))
		if err != nil {
			t.Fatalf("inferSplit: %v", err)
		}
		want := []ir.Shape{{2, 2}, {2, 3}}
		if !reflect.DeepEqual(shapes(got), want) {
			t.Fatalf("shapes = %v, want %v", shapes(got), want)
		}
	})

	t.Run("dynamic_split_input_fallback", func(t *testing.T) {
		n := node(18, 2, []string{"x", "split"}, nil)
		got, err := inferSplit(&ir.Graph{}, n, inputs(ir.Shape{7}))
		if err != nil {
			t.Fatalf("inferSplit: %v", err)
		}
		if len(got) != 2 || got[0].dtype != ir.DataTypeFloat || got[0].shape != nil {
			t.Fatalf("fallback = %+v, want 2 outputs with dtype float and unknown shape", got)
		}
	})

	t.Run("errors", func(t *testing.T) {
		cases := []struct {
			name string
			node *ir.Node
			g    *ir.Graph
			in   []valueInfo
		}{
			{"split_input_length_mismatch", node(18, 3, []string{"x", "split"}, nil), splitGraph(2, 2), inputs(ir.Shape{6})},
			{"split_input_sum_mismatch", node(18, 2, []string{"x", "split"}, nil), splitGraph(2, 2), inputs(ir.Shape{6})},
			{"split_input_negative", node(18, 2, []string{"x", "split"}, nil), splitGraph(-1, 3), inputs(ir.Shape{2})},
			{"split_attr_length_mismatch", node(11, 3, []string{"x"}, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{2, 2}}}), &ir.Graph{}, inputs(ir.Shape{6})},
			{"split_attr_sum_mismatch", node(11, 2, []string{"x"}, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{2, 2}}}), &ir.Graph{}, inputs(ir.Shape{6})},
			{"num_outputs_mismatch", node(18, 2, []string{"x"}, map[string]ir.AttrValue{"num_outputs": ir.AttrInt{Value: 3}}), &ir.Graph{}, inputs(ir.Shape{6})},
			{"num_outputs_zero", node(18, 2, []string{"x"}, map[string]ir.AttrValue{"num_outputs": ir.AttrInt{Value: 0}}), &ir.Graph{}, inputs(ir.Shape{6})},
			{"both_split_input_and_num_outputs", node(18, 2, []string{"x", "split"}, map[string]ir.AttrValue{"num_outputs": ir.AttrInt{Value: 2}}), splitGraph(2, 4), inputs(ir.Shape{6})},
			{"axis_out_of_range", node(18, 2, []string{"x", "split"}, map[string]ir.AttrValue{"axis": ir.AttrInt{Value: 2}}), splitGraph(2, 4), inputs(ir.Shape{6})},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := inferSplit(tc.g, tc.node, tc.in); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})
}

// TestValidateGraphSplitCheck 验证 ValidateGraph 集成：常量 split 的合法/非法总和可被静态发现；
// num_outputs 与输出数匹配且 n>axisSize 时形状推导也生效。
func TestValidateGraphSplitCheck(t *testing.T) {
	build := func(version int64, splitVals []int64, numOutputs int64, nOut int) *ir.Graph {
		outs := make([]string, nOut)
		for i := range outs {
			outs[i] = string(rune('y' + i))
		}
		specs := make([]ir.TensorSpec, nOut)
		for i := range specs {
			specs[i] = ir.TensorSpec{Name: outs[i], DType: ir.DataTypeFloat}
		}
		nodeInputs := []string{"x"}
		inits := map[string]*ir.Initializer{}
		if splitVals != nil {
			nodeInputs = append(nodeInputs, "split")
			inits["split"] = &ir.Initializer{Name: "split", DType: ir.DataTypeInt64, Shape: ir.Shape{int64(len(splitVals))}, Int64Data: splitVals}
		}
		attrs := map[string]ir.AttrValue{"axis": ir.AttrInt{Value: 0}}
		if numOutputs != 0 {
			attrs["num_outputs"] = ir.AttrInt{Value: numOutputs}
		}
		return &ir.Graph{
			Inputs:       []ir.TensorSpec{{Name: "x", DType: ir.DataTypeFloat, Shape: ir.Shape{6}}},
			Outputs:      specs,
			Initializers: inits,
			Nodes:        []*ir.Node{{OpType: "Split", OpsetVersion: version, Inputs: nodeInputs, Outputs: outs, Attrs: attrs}},
		}
	}

	t.Run("valid_const_split", func(t *testing.T) {
		if err := ValidateGraph(build(18, []int64{2, 4}, 0, 2)); err != nil {
			t.Fatalf("ValidateGraph: %v", err)
		}
	})
	t.Run("invalid_const_split_sum", func(t *testing.T) {
		if err := ValidateGraph(build(18, []int64{2, 2}, 0, 2)); err == nil {
			t.Fatal("wrong split sum: expected validation error")
		}
	})
	t.Run("valid_num_outputs", func(t *testing.T) {
		if err := ValidateGraph(build(18, nil, 3, 3)); err != nil {
			t.Fatalf("ValidateGraph num_outputs: %v", err)
		}
	})
	t.Run("num_outputs_count_mismatch", func(t *testing.T) {
		if err := ValidateGraph(build(18, nil, 3, 2)); err == nil {
			t.Fatal("num_outputs mismatch: expected validation error")
		}
	})
}
