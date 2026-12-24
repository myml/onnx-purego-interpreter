package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestCastIntegerWrapsAndFloatSaturates 验证 Cast 的越界语义：
//   - 整数源 → INT8/UINT8：按 ONNX/ORT 截断回绕（与 saturate 无关；saturate 仅针对 float8）；
//   - float32/float64 → INT8/UINT8：保留项目既有的 saturate 夹取行为（超范围夹取，saturate=0 时直接转换）；
//   - 覆盖 int8/int32/int64/uint8 源与 f32 源。
func TestCastIntegerWrapsAndFloatSaturates(t *testing.T) {
	cast := func(version int64, to int64, saturate *int64, in tensor.Tensor) tensor.Tensor {
		attrs := map[string]ir.AttrValue{"to": opset18Int(to)}
		if saturate != nil {
			attrs["saturate"] = opset18Int(*saturate)
		}
		out, err := opCast(opset18Node("Cast", version, attrs, 1), []tensor.Tensor{in})
		if err != nil {
			t.Fatalf("Cast: %v", err)
		}
		return out[0]
	}
	one := func() *int64 { v := int64(1); return &v }
	zero := func() *int64 { v := int64(0); return &v }

	t.Run("int32_to_int8_wraps", func(t *testing.T) {
		in := tensor.NewDense[int32](tensor.Shape{9}, []int32{-300, -129, -128, -1, 0, 127, 128, 255, 300})
		out := cast(18, 3, nil, in)
		want := []int8{-44, 127, -128, -1, 0, 127, -128, -1, 44}
		if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("int32_to_int8_saturate_zero_also_wraps", func(t *testing.T) {
		in := tensor.NewDense[int32](tensor.Shape{6}, []int32{-300, -129, -1, 0, 128, 300})
		out := cast(19, 3, zero(), in)
		want := []int8{-44, 127, -1, 0, -128, 44}
		if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("int64_to_int8", func(t *testing.T) {
		in := tensor.NewDense[int64](tensor.Shape{7}, []int64{-1000, -129, -128, 0, 127, 128, 1000})
		out := cast(18, 3, nil, in)
		want := []int8{24, 127, -128, 0, 127, -128, -24}
		if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("uint8_to_int8", func(t *testing.T) {
		in := tensor.NewDense[uint8](tensor.Shape{6}, []uint8{0, 1, 127, 128, 200, 255})
		out := cast(18, 3, nil, in)
		want := []int8{0, 1, 127, -128, -56, -1}
		if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("default data = %v, want %v", got, want)
		}
		out0 := cast(19, 3, zero(), in)
		want0 := []int8{0, 1, 127, -128, -56, -1}
		if got := out0.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want0) {
			t.Fatalf("saturate=0 data = %v, want %v", got, want0)
		}
	})

	t.Run("int8_to_uint8", func(t *testing.T) {
		in := tensor.NewDense[int8](tensor.Shape{5}, []int8{-128, -1, 0, 1, 127})
		out := cast(18, 2, nil, in)
		want := []uint8{128, 255, 0, 1, 127}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("default data = %v, want %v", got, want)
		}
		out0 := cast(19, 2, zero(), in)
		want0 := []uint8{128, 255, 0, 1, 127}
		if got := out0.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want0) {
			t.Fatalf("saturate=0 data = %v, want %v", got, want0)
		}
	})

	t.Run("int32_to_uint8", func(t *testing.T) {
		in := tensor.NewDense[int32](tensor.Shape{8}, []int32{-300, -1, 0, 127, 128, 255, 256, 300})
		out := cast(18, 2, nil, in)
		want := []uint8{212, 255, 0, 127, 128, 255, 0, 44}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("default data = %v, want %v", got, want)
		}
		out0 := cast(19, 2, zero(), in)
		want0 := []uint8{212, 255, 0, 127, 128, 255, 0, 44}
		if got := out0.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want0) {
			t.Fatalf("saturate=0 data = %v, want %v", got, want0)
		}
	})

	t.Run("int64_to_uint8", func(t *testing.T) {
		in := tensor.NewDense[int64](tensor.Shape{5}, []int64{-1, 0, 255, 256, 70000})
		out := cast(18, 2, nil, in)
		want := []uint8{255, 0, 255, 0, 112}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("default data = %v, want %v", got, want)
		}
		out0 := cast(19, 2, zero(), in)
		want0 := []uint8{255, 0, 255, 0, 112}
		if got := out0.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want0) {
			t.Fatalf("saturate=0 data = %v, want %v", got, want0)
		}
	})

	t.Run("f32_to_int8_uint8_consistency", func(t *testing.T) {
		vals := []float32{-200.9, -129, -128, -1.9, -0.9, 0, 0.9, 1.9, 127, 127.9, 128, 255.9, 256, 300}
		in := opset18FloatTensor(tensor.Shape{len(vals)}, vals...)
		outI8 := cast(18, 3, one(), in)
		wantI8 := []int8{-128, -128, -128, -1, 0, 0, 0, 1, 127, 127, 127, 127, 127, 127}
		if got := outI8.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, wantI8) {
			t.Fatalf("f32->int8 data = %v, want %v", got, wantI8)
		}
		outU8 := cast(18, 2, one(), in)
		wantU8 := []uint8{0, 0, 0, 0, 0, 0, 0, 1, 127, 127, 128, 255, 255, 255}
		if got := outU8.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, wantU8) {
			t.Fatalf("f32->uint8 data = %v, want %v", got, wantU8)
		}
	})

	t.Run("version_boundaries_13_18_19", func(t *testing.T) {
		in := tensor.NewDense[int32](tensor.Shape{2}, []int32{-300, 300})
		for _, version := range []int64{13, 18, 19} {
			out := cast(version, 3, nil, in)
			want := []int8{-44, 44}
			if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
				t.Fatalf("v%d default data = %v, want %v", version, got, want)
			}
		}
		out19 := cast(19, 3, one(), in)
		if got := out19.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, []int8{-44, 44}) {
			t.Fatalf("v19 saturate=1 data = %v", got)
		}
		out19zero := cast(19, 3, zero(), in)
		if got := out19zero.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, []int8{-44, 44}) {
			t.Fatalf("v19 saturate=0 data = %v", got)
		}
	})
}
