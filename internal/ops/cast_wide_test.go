package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestCastWideIntegerTargets 验证 Cast 宽整型目标（uint16/int16/uint32/uint64）：
//   - int→int 按 ONNX/ORT 截断回绕（含负值、越界、64 位边界）；
//   - float→宽整型保留既有 saturate 偏差：默认 saturate=1 时夹取到目标范围，
//     saturate=0 时直接转换（测试用范围内值避免 Go 越界转换的实现相关行为）；
//   - 新整型类型也可作为源转换为既有目标（类型矩阵）；
//   - 版本边界（13/18/19）与 CastLike 目标类型；f16/bf16 仍显式报错。
func TestCastWideIntegerTargets(t *testing.T) {
	cast := func(version int64, to int64, saturate *int64, in tensor.Tensor) tensor.Tensor {
		attrs := map[string]ir.AttrValue{"to": opset18Int(to)}
		if saturate != nil {
			attrs["saturate"] = opset18Int(*saturate)
		}
		out, err := opCast(opset18Node("Cast", version, attrs, 1), []tensor.Tensor{in})
		if err != nil {
			t.Fatalf("Cast(to=%d, v%d): %v", to, version, err)
		}
		return out[0]
	}
	one := func() *int64 { v := int64(1); return &v }
	zero := func() *int64 { v := int64(0); return &v }

	intToIntCases := []struct {
		name string
		to   int64
		in   tensor.Tensor
		want any
	}{
		{
			name: "int32_to_uint16_wraps",
			to:   4,
			in:   tensor.NewDense[int32](tensor.Shape{9}, []int32{-70000, -65536, -65535, -1, 0, 1, 65535, 65536, 70000}),
			want: []uint16{61072, 0, 1, 65535, 0, 1, 65535, 0, 4464},
		},
		{
			name: "int64_to_int16_wraps",
			to:   5,
			in:   tensor.NewDense[int64](tensor.Shape{11}, []int64{-40000, -32769, -32768, -1, 0, 1, 32767, 32768, 40000, 65536, -65536}),
			want: []int16{25536, 32767, -32768, -1, 0, 1, 32767, -32768, -25536, 0, 0},
		},
		{
			name: "int64_to_uint32_wraps",
			to:   12,
			in:   tensor.NewDense[int64](tensor.Shape{8}, []int64{-4294967296, -4294967295, -1, 0, 1, 4294967295, 4294967296, 4294967297}),
			want: []uint32{0, 1, 4294967295, 0, 1, 4294967295, 0, 1},
		},
		{
			name: "int64_to_uint64_wraps",
			to:   13,
			in:   tensor.NewDense[int64](tensor.Shape{6}, []int64{-2, -1, 0, 1, 9223372036854775807, -9223372036854775808}),
			want: []uint64{18446744073709551614, 18446744073709551615, 0, 1, 9223372036854775807, 9223372036854775808},
		},
		{
			name: "uint64_to_int16_int32_int64_uint32",
			to:   5,
			in:   tensor.NewDense[uint64](tensor.Shape{6}, []uint64{0, 1, 65535, 65536, 18446744073709551615, 9223372036854775808}),
			want: []int16{0, 1, -1, 0, -1, 0},
		},
		{
			name: "uint64_to_int32_wraps",
			to:   6,
			in:   tensor.NewDense[uint64](tensor.Shape{6}, []uint64{0, 1, 65535, 65536, 18446744073709551615, 9223372036854775808}),
			want: []int32{0, 1, 65535, 65536, -1, 0},
		},
		{
			name: "uint64_to_int64_wraps",
			to:   7,
			in:   tensor.NewDense[uint64](tensor.Shape{6}, []uint64{0, 1, 65535, 65536, 18446744073709551615, 9223372036854775808}),
			want: []int64{0, 1, 65535, 65536, -1, -9223372036854775808},
		},
		{
			name: "uint16_to_int8_wraps",
			to:   3,
			in:   tensor.NewDense[uint16](tensor.Shape{9}, []uint16{0, 1, 127, 128, 255, 256, 32768, 40000, 65535}),
			want: []int8{0, 1, 127, -128, -1, 0, 0, 64, -1},
		},
		{
			name: "int16_to_uint32_wraps",
			to:   12,
			in:   tensor.NewDense[int16](tensor.Shape{4}, []int16{-32768, -1, 0, 32767}),
			want: []uint32{4294934528, 4294967295, 0, 32767},
		},
		{
			name: "uint32_to_int32_wraps",
			to:   6,
			in:   tensor.NewDense[uint32](tensor.Shape{5}, []uint32{0, 1, 2147483647, 2147483648, 4294967295}),
			want: []int32{0, 1, 2147483647, -2147483648, -1},
		},
	}
	for _, tc := range intToIntCases {
		t.Run(tc.name, func(t *testing.T) {
			got := cast(18, tc.to, nil, tc.in)
			switch want := tc.want.(type) {
			case []uint16:
				if !reflect.DeepEqual(got.(*tensor.Dense[uint16]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[uint16]).Data(), want)
				}
			case []int16:
				if !reflect.DeepEqual(got.(*tensor.Dense[int16]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[int16]).Data(), want)
				}
			case []uint32:
				if !reflect.DeepEqual(got.(*tensor.Dense[uint32]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[uint32]).Data(), want)
				}
			case []uint64:
				if !reflect.DeepEqual(got.(*tensor.Dense[uint64]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[uint64]).Data(), want)
				}
			case []int32:
				if !reflect.DeepEqual(got.(*tensor.Dense[int32]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[int32]).Data(), want)
				}
			case []int64:
				if !reflect.DeepEqual(got.(*tensor.Dense[int64]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[int64]).Data(), want)
				}
			case []int8:
				if !reflect.DeepEqual(got.(*tensor.Dense[int8]).Data(), want) {
					t.Fatalf("data = %v, want %v", got.(*tensor.Dense[int8]).Data(), want)
				}
			default:
				t.Fatalf("unhandled want type %T", tc.want)
			}
		})
	}

	t.Run("float32_to_uint16_saturate", func(t *testing.T) {
		in := opset18FloatTensor(tensor.Shape{8}, -5, 0, 1.9, 65535, 65535.9, 65536, 70000, 1)
		got := cast(18, 4, one(), in).(*tensor.Dense[uint16]).Data()
		want := []uint16{0, 0, 1, 65535, 65535, 65535, 65535, 1}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f32->uint16 saturate data = %v, want %v", got, want)
		}
	})
	t.Run("float32_to_uint16_saturate_zero_in_range", func(t *testing.T) {
		in := opset18FloatTensor(tensor.Shape{4}, -0.9, 0, 1.9, 65535)
		got := cast(19, 4, zero(), in).(*tensor.Dense[uint16]).Data()
		want := []uint16{0, 0, 1, 65535}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f32->uint16 saturate=0 data = %v, want %v", got, want)
		}
	})

	t.Run("float64_to_int16_saturate", func(t *testing.T) {
		in := tensor.NewDense[float64](tensor.Shape{8}, []float64{-40000, -32768.9, -1.9, 0, 1.9, 32767.9, 32768, 40000})
		got := cast(18, 5, nil, in).(*tensor.Dense[int16]).Data()
		want := []int16{-32768, -32768, -1, 0, 1, 32767, 32767, 32767}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f64->int16 data = %v, want %v", got, want)
		}
	})
	t.Run("float64_to_uint32_saturate", func(t *testing.T) {
		in := tensor.NewDense[float64](tensor.Shape{6}, []float64{-1, 0, 1.9, 4294967295, 4294967296, 5e9})
		got := cast(18, 12, nil, in).(*tensor.Dense[uint32]).Data()
		want := []uint32{0, 0, 1, 4294967295, 4294967295, 4294967295}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f64->uint32 data = %v, want %v", got, want)
		}
	})
	t.Run("float64_to_uint64_saturate", func(t *testing.T) {
		in := tensor.NewDense[float64](tensor.Shape{5}, []float64{-1, 0, 1.9, 1e19, 2e19})
		got := cast(18, 13, nil, in).(*tensor.Dense[uint64]).Data()
		want := []uint64{0, 0, 1, 10000000000000000000, 18446744073709551615}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f64->uint64 data = %v, want %v", got, want)
		}
	})
	t.Run("float32_to_uint64_saturate", func(t *testing.T) {
		in := opset18FloatTensor(tensor.Shape{3}, -1, 0, 2e19)
		got := cast(18, 13, nil, in).(*tensor.Dense[uint64]).Data()
		want := []uint64{0, 0, 18446744073709551615}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("f32->uint64 data = %v, want %v", got, want)
		}
	})

	t.Run("new_sources_to_existing_targets", func(t *testing.T) {
		u16 := tensor.NewDense[uint16](tensor.Shape{4}, []uint16{0, 1, 300, 65535})
		if got := cast(18, 1, nil, u16).(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{0, 1, 300, 65535}) {
			t.Fatalf("uint16->float32 = %v", got)
		}
		if got := cast(18, 11, nil, u16).(*tensor.Dense[float64]).Data(); !reflect.DeepEqual(got, []float64{0, 1, 300, 65535}) {
			t.Fatalf("uint16->double = %v", got)
		}
		if got := cast(18, 7, nil, u16).(*tensor.Dense[int64]).Data(); !reflect.DeepEqual(got, []int64{0, 1, 300, 65535}) {
			t.Fatalf("uint16->int64 = %v", got)
		}
		if got := cast(18, 9, nil, u16).(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, []uint8{0, 1, 1, 1}) {
			t.Fatalf("uint16->bool = %v", got)
		}
		i16 := tensor.NewDense[int16](tensor.Shape{4}, []int16{-32768, -1, 0, 32767})
		if got := cast(18, 6, nil, i16).(*tensor.Dense[int32]).Data(); !reflect.DeepEqual(got, []int32{-32768, -1, 0, 32767}) {
			t.Fatalf("int16->int32 = %v", got)
		}
		if got := cast(18, 2, nil, i16).(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, []uint8{0, 255, 0, 255}) {
			t.Fatalf("int16->uint8 = %v", got)
		}
		u32 := tensor.NewDense[uint32](tensor.Shape{2}, []uint32{4294967295, 2147483648})
		if got := cast(18, 11, nil, u32).(*tensor.Dense[float64]).Data(); !reflect.DeepEqual(got, []float64{4294967295, 2147483648}) {
			t.Fatalf("uint32->double = %v", got)
		}
		u64 := tensor.NewDense[uint64](tensor.Shape{3}, []uint64{18446744073709551615, 9223372036854775808, 1})
		if got := cast(18, 7, nil, u64).(*tensor.Dense[int64]).Data(); !reflect.DeepEqual(got, []int64{-1, -9223372036854775808, 1}) {
			t.Fatalf("uint64->int64 = %v", got)
		}
		if got := cast(18, 9, nil, u64).(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, []uint8{1, 1, 1}) {
			t.Fatalf("uint64->bool = %v", got)
		}
	})

	t.Run("version_boundaries_13_18_19", func(t *testing.T) {
		inI := tensor.NewDense[int32](tensor.Shape{2}, []int32{-1, 70000})
		inF := opset18FloatTensor(tensor.Shape{2}, -1, 70000)
		for _, version := range []int64{13, 18, 19} {
			if got := cast(version, 4, nil, inI).(*tensor.Dense[uint16]).Data(); !reflect.DeepEqual(got, []uint16{65535, 4464}) {
				t.Fatalf("v%d int->uint16 = %v", version, got)
			}
			if got := cast(version, 4, nil, inF).(*tensor.Dense[uint16]).Data(); !reflect.DeepEqual(got, []uint16{0, 65535}) {
				t.Fatalf("v%d f32->uint16 saturate = %v", version, got)
			}
		}
		// saturate=0 时不做夹取；用范围内值验证直接转换（越界浮点转换在 Go 中实现相关）。
		inRange := opset18FloatTensor(tensor.Shape{2}, 1.9, 65535)
		if got := cast(19, 4, zero(), inRange).(*tensor.Dense[uint16]).Data(); !reflect.DeepEqual(got, []uint16{1, 65535}) {
			t.Fatalf("v19 f32->uint16 saturate=0 in-range = %v", got)
		}
	})

	t.Run("cast_like_wide_targets", func(t *testing.T) {
		x := tensor.NewDense[int32](tensor.Shape{2}, []int32{65537, -1})
		cases := []struct {
			name   string
			target tensor.Tensor
			want   any
		}{
			{"uint16", tensor.NewDense[uint16](tensor.Shape{1}, []uint16{0}), []uint16{1, 65535}},
			{"int16", tensor.NewDense[int16](tensor.Shape{1}, []int16{0}), []int16{1, -1}},
			{"uint32", tensor.NewDense[uint32](tensor.Shape{1}, []uint32{0}), []uint32{65537, 4294967295}},
			{"uint64", tensor.NewDense[uint64](tensor.Shape{1}, []uint64{0}), []uint64{65537, 18446744073709551615}},
		}
		for _, tc := range cases {
			out, err := opCastLike(opset18Node("CastLike", 18, nil, 1), []tensor.Tensor{x, tc.target})
			if err != nil {
				t.Fatalf("CastLike %s: %v", tc.name, err)
			}
			switch want := tc.want.(type) {
			case []uint16:
				if !reflect.DeepEqual(out[0].(*tensor.Dense[uint16]).Data(), want) {
					t.Fatalf("CastLike %s = %v", tc.name, out[0].(*tensor.Dense[uint16]).Data())
				}
			case []int16:
				if !reflect.DeepEqual(out[0].(*tensor.Dense[int16]).Data(), want) {
					t.Fatalf("CastLike %s = %v", tc.name, out[0].(*tensor.Dense[int16]).Data())
				}
			case []uint32:
				if !reflect.DeepEqual(out[0].(*tensor.Dense[uint32]).Data(), want) {
					t.Fatalf("CastLike %s = %v", tc.name, out[0].(*tensor.Dense[uint32]).Data())
				}
			case []uint64:
				if !reflect.DeepEqual(out[0].(*tensor.Dense[uint64]).Data(), want) {
					t.Fatalf("CastLike %s = %v", tc.name, out[0].(*tensor.Dense[uint64]).Data())
				}
			}
		}
	})

	t.Run("f16_bf16_still_explicit_errors", func(t *testing.T) {
		in := tensor.NewDense[int32](tensor.Shape{1}, []int32{1})
		for _, to := range []int64{10, 16} {
			if _, err := opCast(opset18Node("Cast", 18, map[string]ir.AttrValue{"to": opset18Int(to)}, 1), []tensor.Tensor{in}); err == nil {
				t.Fatalf("Cast to %d: expected explicit error", to)
			}
		}
	})
}
