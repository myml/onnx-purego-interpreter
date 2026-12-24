package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// runBitwiseBroadcastType 验证 BitwiseAnd/Or/Xor 对 [2,1] 与 [1,3] 的多向广播（结果 [2,3]）
// 在全部 8 种整型上均成立；数值 6/3 与 5/10/12 均在各类型范围内。
func runBitwiseBroadcastType[T bitwiseNumeric](t *testing.T, wantAnd, wantOr, wantXor []T) {
	t.Helper()
	a := tensor.NewDense[T](tensor.Shape{2, 1}, []T{6, 3})
	b := tensor.NewDense[T](tensor.Shape{1, 3}, []T{5, 10, 12})
	ops := []struct {
		name string
		fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
		want []T
	}{
		{"BitwiseAnd", opBitwiseAnd, wantAnd},
		{"BitwiseOr", opBitwiseOr, wantOr},
		{"BitwiseXor", opBitwiseXor, wantXor},
	}
	for _, o := range ops {
		out, err := o.fn(opset18Node(o.name, 18, nil, 1), []tensor.Tensor{a, b})
		if err != nil {
			t.Fatalf("%s: %v", o.name, err)
		}
		if !out[0].Shape().Equal(tensor.Shape{2, 3}) {
			t.Fatalf("%s shape = %v, want [2 3]", o.name, out[0].Shape())
		}
		if got := out[0].(*tensor.Dense[T]).Data(); !reflect.DeepEqual(got, o.want) {
			t.Fatalf("%s data = %v, want %v", o.name, got, o.want)
		}
	}
}

// TestBitwiseBroadcasting 验证 Bitwise 多向广播（对齐 ONNX/ORT）：
//   - 全部 8 种整型 [2,1] × [1,3]；
//   - 3D 多向广播 [2,1,3] × [4,3] → [2,4,3]（ORT 期望值）；
//   - [2,6] × [3] 与 uint64 [2,1] × [1,2]（ORT 期望值）；
//   - 标量广播（0 维张量与 [2,2]）；
//   - 不可广播形状显式报错；版本 18/21 行为一致。
func TestBitwiseBroadcasting(t *testing.T) {
	t.Run("all_integer_types_2d_broadcast", func(t *testing.T) {
		runBitwiseBroadcastType(t, []int8{4, 2, 4, 1, 2, 0}, []int8{7, 14, 14, 7, 11, 15}, []int8{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []int16{4, 2, 4, 1, 2, 0}, []int16{7, 14, 14, 7, 11, 15}, []int16{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []int32{4, 2, 4, 1, 2, 0}, []int32{7, 14, 14, 7, 11, 15}, []int32{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []int64{4, 2, 4, 1, 2, 0}, []int64{7, 14, 14, 7, 11, 15}, []int64{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []uint8{4, 2, 4, 1, 2, 0}, []uint8{7, 14, 14, 7, 11, 15}, []uint8{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []uint16{4, 2, 4, 1, 2, 0}, []uint16{7, 14, 14, 7, 11, 15}, []uint16{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []uint32{4, 2, 4, 1, 2, 0}, []uint32{7, 14, 14, 7, 11, 15}, []uint32{3, 12, 10, 6, 9, 15})
		runBitwiseBroadcastType(t, []uint64{4, 2, 4, 1, 2, 0}, []uint64{7, 14, 14, 7, 11, 15}, []uint64{3, 12, 10, 6, 9, 15})
	})

	t.Run("int32_3d_multidirectional", func(t *testing.T) {
		a := tensor.NewDense[int32](tensor.Shape{2, 1, 3}, []int32{1, 2, 3, 4, 5, 6})
		b := tensor.NewDense[int32](tensor.Shape{4, 3}, []int32{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18})
		cases := []struct {
			name string
			fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
			want []int32
		}{
			{"BitwiseAnd", opBitwiseAnd, []int32{1, 0, 1, 0, 2, 0, 1, 2, 3, 0, 0, 2, 4, 0, 0, 0, 1, 4, 4, 4, 6, 0, 1, 2}},
			{"BitwiseOr", opBitwiseOr, []int32{7, 10, 11, 11, 11, 15, 13, 14, 15, 17, 19, 19, 7, 13, 15, 14, 15, 14, 13, 15, 15, 20, 21, 22}},
			{"BitwiseXor", opBitwiseXor, []int32{6, 10, 10, 11, 9, 15, 12, 12, 12, 17, 19, 17, 3, 13, 15, 14, 14, 10, 9, 11, 9, 20, 20, 20}},
		}
		for _, tc := range cases {
			out, err := tc.fn(opset18Node(tc.name, 18, nil, 1), []tensor.Tensor{a, b})
			if err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			if !out[0].Shape().Equal(tensor.Shape{2, 4, 3}) {
				t.Fatalf("%s shape = %v, want [2 4 3]", tc.name, out[0].Shape())
			}
			if got := out[0].(*tensor.Dense[int32]).Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("%s data = %v, want %v", tc.name, got, tc.want)
			}
		}
	})

	t.Run("uint16_and_uint64_ort_expected", func(t *testing.T) {
		a16 := tensor.NewDense[uint16](tensor.Shape{2, 3}, []uint16{0x00FF, 0x0F0F, 0x1234, 0xF0F0, 0x8001, 0xFFFF})
		b16 := tensor.NewDense[uint16](tensor.Shape{3}, []uint16{0x00FF, 0x00F0, 0x0F0F})
		checks16 := []struct {
			name string
			fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
			want []uint16
		}{
			{"BitwiseAnd", opBitwiseAnd, []uint16{255, 0, 516, 240, 0, 3855}},
			{"BitwiseOr", opBitwiseOr, []uint16{255, 4095, 7999, 61695, 33009, 65535}},
			{"BitwiseXor", opBitwiseXor, []uint16{0, 4095, 7483, 61455, 33009, 61680}},
		}
		for _, tc := range checks16 {
			out, err := tc.fn(opset18Node(tc.name, 18, nil, 1), []tensor.Tensor{a16, b16})
			if err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			if got := out[0].(*tensor.Dense[uint16]).Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("%s uint16 data = %v, want %v", tc.name, got, tc.want)
			}
		}

		a64 := tensor.NewDense[uint64](tensor.Shape{2, 1}, []uint64{18446744073709551615, 9223372036854775808})
		b64 := tensor.NewDense[uint64](tensor.Shape{1, 2}, []uint64{15, 255})
		checks64 := []struct {
			name string
			fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
			want []uint64
		}{
			{"BitwiseAnd", opBitwiseAnd, []uint64{15, 255, 0, 0}},
			{"BitwiseOr", opBitwiseOr, []uint64{18446744073709551615, 18446744073709551615, 9223372036854775823, 9223372036854776063}},
			{"BitwiseXor", opBitwiseXor, []uint64{18446744073709551600, 18446744073709551360, 9223372036854775823, 9223372036854776063}},
		}
		for _, tc := range checks64 {
			out, err := tc.fn(opset18Node(tc.name, 18, nil, 1), []tensor.Tensor{a64, b64})
			if err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			if !out[0].Shape().Equal(tensor.Shape{2, 2}) {
				t.Fatalf("%s uint64 shape = %v, want [2 2]", tc.name, out[0].Shape())
			}
			if got := out[0].(*tensor.Dense[uint64]).Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("%s uint64 data = %v, want %v", tc.name, got, tc.want)
			}
		}
	})

	t.Run("scalar_broadcast", func(t *testing.T) {
		a := tensor.NewDense[uint8](tensor.Shape{2, 2}, []uint8{1, 2, 3, 4})
		scalar := tensor.NewDense[uint8](tensor.Shape{}, []uint8{0x0F})
		checks := []struct {
			name string
			fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
			want []uint8
		}{
			{"BitwiseAnd", opBitwiseAnd, []uint8{1, 2, 3, 4}},
			{"BitwiseOr", opBitwiseOr, []uint8{15, 15, 15, 15}},
			{"BitwiseXor", opBitwiseXor, []uint8{14, 13, 12, 11}},
		}
		for _, tc := range checks {
			out, err := tc.fn(opset18Node(tc.name, 18, nil, 1), []tensor.Tensor{a, scalar})
			if err != nil {
				t.Fatalf("%s scalar: %v", tc.name, err)
			}
			if !out[0].Shape().Equal(tensor.Shape{2, 2}) {
				t.Fatalf("%s scalar shape = %v, want [2 2]", tc.name, out[0].Shape())
			}
			if got := out[0].(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("%s scalar data = %v, want %v", tc.name, got, tc.want)
			}
		}
	})

	t.Run("incompatible_shape_and_version_boundary", func(t *testing.T) {
		a := tensor.NewDense[int32](tensor.Shape{2, 3}, []int32{1, 2, 3, 4, 5, 6})
		bad := tensor.NewDense[int32](tensor.Shape{2, 2}, []int32{1, 2, 3, 4})
		if _, err := opBitwiseAnd(opset18Node("BitwiseAnd", 18, nil, 1), []tensor.Tensor{a, bad}); err == nil {
			t.Fatal("incompatible shapes: expected error")
		}
		// 版本 18 与 21 广播结果一致。
		b := tensor.NewDense[int32](tensor.Shape{1, 3}, []int32{7, 8, 9})
		for _, version := range []int64{18, 21} {
			out, err := opBitwiseOr(opset18Node("BitwiseOr", version, nil, 1), []tensor.Tensor{a, b})
			if err != nil {
				t.Fatalf("v%d BitwiseOr: %v", version, err)
			}
			want := []int32{7, 10, 11, 7, 13, 15}
			if got := out[0].(*tensor.Dense[int32]).Data(); !reflect.DeepEqual(got, want) {
				t.Fatalf("v%d data = %v, want %v", version, got, want)
			}
		}
	})
}
