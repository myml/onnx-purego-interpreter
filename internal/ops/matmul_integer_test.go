package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestMatMulInteger 校验 uint8/int8 输入、标量零点和 INT32 输出。
func TestMatMulInteger(t *testing.T) {
	a := tensor.NewDense[uint8](tensor.Shape{2, 3}, []uint8{10, 20, 30, 40, 50, 60})
	b := tensor.NewDense[uint8](tensor.Shape{3, 2}, []uint8{1, 2, 3, 4, 5, 6})
	azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{5})
	bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{2})

	out, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
	if err != nil {
		t.Fatal(err)
	}
	got := out[0].(*tensor.Dense[int32])
	if !got.Shape().Equal(tensor.Shape{2, 2}) {
		t.Fatalf("MatMulInteger shape: got %v, want [2 2]", got.Shape())
	}
	if got.DType() != tensor.DTypeInt32 {
		t.Fatalf("MatMulInteger dtype: got %v, want int32", got.DType())
	}
	// (10-5)*(1-2)+(20-5)*(3-2)+(30-5)*(5-2) = -5+15+75 = 85
	// (10-5)*(2-2)+(20-5)*(4-2)+(30-5)*(6-2) = 0+30+100 = 130
	// 第二行：35*(-1)+45*1+55*3 = 175；35*0+45*2+55*4 = 310
	assertInt32Data(t, "MatMulInteger", got.Data(), []int32{85, 130, 175, 310})

	// 3-D A × 2-D B：只做批量展平，B 复用。
	a3 := tensor.NewDense[int8](tensor.Shape{1, 2, 2}, []int8{1, 2, 3, 4})
	b3 := tensor.NewDense[int8](tensor.Shape{2, 2}, []int8{1, 0, 0, 1})
	out3, err := opMatMulInteger(nil, []tensor.Tensor{a3, b3})
	if err != nil {
		t.Fatal(err)
	}
	got3 := out3[0].(*tensor.Dense[int32])
	if !got3.Shape().Equal(tensor.Shape{1, 2, 2}) {
		t.Fatalf("MatMulInteger 3D shape: got %v, want [1 2 2]", got3.Shape())
	}
	assertInt32Data(t, "MatMulInteger 3D", got3.Data(), []int32{1, 2, 3, 4})
}

// TestMatMulIntegerErrors 校验形状不匹配、非标量零点和混合类型会明确报错。
func TestMatMulIntegerErrors(t *testing.T) {
	a := tensor.NewDense[uint8](tensor.Shape{2, 3}, []uint8{1, 2, 3, 4, 5, 6})
	badB := tensor.NewDense[uint8](tensor.Shape{2, 2}, []uint8{1, 2, 3, 4})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, badB}); err == nil {
		t.Fatal("expected error for inner dimension mismatch")
	}
	b := tensor.NewDense[uint8](tensor.Shape{3, 2}, []uint8{1, 2, 3, 4, 5, 6})
	badZP := tensor.NewDense[uint8](tensor.Shape{2}, []uint8{1, 2})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, b, badZP}); err == nil {
		t.Fatal("expected error for non-scalar zero point")
	}
	wrongB := tensor.NewDense[int8](tensor.Shape{3, 2}, []int8{1, 2, 3, 4, 5, 6})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, wrongB}); err == nil {
		t.Fatal("expected error for mixed input types")
	}
}
