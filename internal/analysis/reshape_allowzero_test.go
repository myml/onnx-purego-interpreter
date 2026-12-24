package analysis

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
)

// TestInferReshapeAllowZero 验证 shape 推断对 Reshape-14 allowzero 的处理：
// allowzero=0 时 0 复制输入维度，allowzero=1 时 0 是显式零维；
// 同时含 0 与 -1 时（allowzero=1）保留 -1 作为未知维。
func TestInferReshapeAllowZero(t *testing.T) {
	in := []valueInfo{{dtype: ir.DataTypeFloat, shape: ir.Shape{2, 3}}}
	cases := []struct {
		name      string
		dims      []int64
		allowZero int64
		version   int64
		want      ir.Shape
	}{
		{name: "default_zero_copies_input_dim", dims: []int64{0, 2}, allowZero: 0, version: 14, want: ir.Shape{2, 2}},
		{name: "allowzero_literal_zero", dims: []int64{0, 2}, allowZero: 1, version: 14, want: ir.Shape{0, 2}},
		{name: "allowzero_zero_and_negone_invalid", dims: []int64{0, 2, -1}, allowZero: 1, version: 14, want: ir.Shape{0, 2, -1}},
		{name: "allowzero_negone_inference", dims: []int64{-1, 2}, allowZero: 1, version: 14, want: ir.Shape{3, 2}},
		{name: "default_zero_beyond_rank_is_one", dims: []int64{0, 2, 0}, allowZero: 0, version: 14, want: ir.Shape{2, 2, 1}},
		{name: "v13_ignores_allowzero", dims: []int64{0, 2}, allowZero: 1, version: 13, want: ir.Shape{2, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dims := append([]int64(nil), tc.dims...)
			g := &ir.Graph{Initializers: map[string]*ir.Initializer{
				"shape": {Name: "shape", DType: ir.DataTypeInt64, Shape: ir.Shape{int64(len(dims))}, Int64Data: dims},
			}}
			attrs := map[string]ir.AttrValue{}
			if tc.allowZero != 0 {
				attrs["allowzero"] = ir.AttrInt{Value: tc.allowZero}
			}
			node := &ir.Node{OpType: "Reshape", OpsetVersion: tc.version, Inputs: []string{"x", "shape"}, Outputs: []string{"y"}, Attrs: attrs}
			got := inferReshape(g, node, in)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("inferReshape = %v, want %v", got, tc.want)
			}
		})
	}
}
