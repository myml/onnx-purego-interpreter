package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestConvTranspose1D 用一个小型一维转置卷积校验输出长度、padding、stride 和 bias。
func TestConvTranspose1D(t *testing.T) {
	x := tensor.NewDense[float32](tensor.Shape{1, 1, 2}, []float32{1, 2})
	w := tensor.NewDense[float32](tensor.Shape{1, 1, 3}, []float32{1, 2, 1})
	b := tensor.NewDense[float32](tensor.Shape{1}, []float32{0.5})
	node := makeNode("ConvTranspose", map[string]ir.AttrValue{
		"strides":        ir.AttrInts{Value: []int64{2}},
		"pads":           ir.AttrInts{Value: []int64{1, 1}},
		"dilations":      ir.AttrInts{Value: []int64{1}},
		"group":          ir.AttrInt{Value: 1},
		"kernel_shape":   ir.AttrInts{Value: []int64{3}},
		"output_padding": ir.AttrInts{Value: []int64{0}},
	})
	out, err := convTranspose1d(x, w, b, node)
	if err != nil {
		t.Fatal(err)
	}
	if !out.Shape().Equal(tensor.Shape{1, 1, 3}) {
		t.Fatalf("ConvTranspose1D shape: got %v, want [1 1 3]", out.Shape())
	}
	assertClose(t, "ConvTranspose1D", out.Data(), []float32{2.5, 3.5, 4.5}, 1e-6)

	// 校验 opConvTranspose 会按维度分派到 1-D 实现。
	opOut, err := opConvTranspose(node, []tensor.Tensor{x, w, b})
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "ConvTranspose dispatch", opOut[0].(*tensor.Dense[float32]).Data(), []float32{2.5, 3.5, 4.5}, 1e-6)
}
