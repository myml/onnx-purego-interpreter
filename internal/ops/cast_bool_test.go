package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestCastFromBool 覆盖 bool（运行时用 uint8 表示）到整型和浮点型的转换。
// MeloTTS 的 flow 子图会用 GreaterOrEqual 产生掩码，再 Cast 成 int64 参与索引计算。
func TestCastFromBool(t *testing.T) {
	input := tensor.NewDense[uint8](tensor.Shape{4}, []uint8{0, 1, 1, 0})

	toInt64, err := opCast(makeNode("Cast", map[string]ir.AttrValue{
		"to": ir.AttrInt{Value: 7},
	}), []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	assertInt64Data(t, "Cast bool->int64", toInt64[0].(*tensor.Dense[int64]).Data(), []int64{0, 1, 1, 0})

	toInt32, err := opCast(makeNode("Cast", map[string]ir.AttrValue{
		"to": ir.AttrInt{Value: 6},
	}), []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	assertInt32Data(t, "Cast bool->int32", toInt32[0].(*tensor.Dense[int32]).Data(), []int32{0, 1, 1, 0})

	toDouble, err := opCast(makeNode("Cast", map[string]ir.AttrValue{
		"to": ir.AttrInt{Value: 11},
	}), []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "Cast bool->double", []float32{
		float32(toDouble[0].(*tensor.Dense[float64]).Data()[0]),
		float32(toDouble[0].(*tensor.Dense[float64]).Data()[1]),
		float32(toDouble[0].(*tensor.Dense[float64]).Data()[2]),
		float32(toDouble[0].(*tensor.Dense[float64]).Data()[3]),
	}, []float32{0, 1, 1, 0}, 1e-6)
}
