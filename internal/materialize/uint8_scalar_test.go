package materialize

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestMaterializeUint8ScalarFromInt32Data 覆盖量化模型 zero_point 常见的存储方式：
// dtype=uint8、shape=[]、数据放在 int32_data 中。
func TestMaterializeUint8ScalarFromInt32Data(t *testing.T) {
	init := &ir.Initializer{Name: "zp", DType: ir.DataTypeUint8, Shape: ir.Shape{}, Int32Data: []int32{121}}
	got, err := Tensor(init)
	if err != nil {
		t.Fatal(err)
	}
	if got.Len() != 1 {
		t.Fatalf("uint8 scalar len: got %d, want 1", got.Len())
	}
	if got.DType() != tensor.DTypeUint8 {
		t.Fatalf("uint8 scalar dtype: got %v, want uint8", got.DType())
	}

	init8 := &ir.Initializer{Name: "zp8", DType: ir.DataTypeInt8, Shape: ir.Shape{}, Int32Data: []int32{-7}}
	tensor8, err := Tensor(init8)
	if err != nil {
		t.Fatal(err)
	}
	if tensor8.Len() != 1 {
		t.Fatalf("int8 scalar len: got %d, want 1", tensor8.Len())
	}
}
