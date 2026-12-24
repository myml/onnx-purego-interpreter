package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// ---- Split: split 输入与 num_outputs 组合/边界校验 ----

// TestSplitInputValidation 验证 Split-18 的 split 输入：长度必须等于输出数、总和等于
// 被切分轴长度、非负、类型必须是 int64；空 split 输入不再静默回退；与 num_outputs
// 同时出现时在 v18 显式报错；旧版本（v17）仍忽略 num_outputs 属性以保持旧行为。
func TestSplitInputValidation(t *testing.T) {
	x := func(n int) *tensor.Dense[float32] {
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(i + 1)
		}
		return tensor.NewDense[float32](tensor.Shape{n}, data)
	}
	splitNode := func(version int64, nOut int, attrs map[string]ir.AttrValue) *ir.Node {
		if attrs == nil {
			attrs = map[string]ir.AttrValue{}
		}
		if _, ok := attrs["axis"]; !ok {
			attrs["axis"] = opset18Int(0)
		}
		return opset18Node("Split", version, attrs, nOut)
	}
	int64s := func(v ...int64) *tensor.Dense[int64] { return opset18Int64Tensor(v...) }
	emptyInt64 := func() *tensor.Dense[int64] { return tensor.NewDense[int64](tensor.Shape{0}, nil) }

	t.Run("valid_split_input", func(t *testing.T) {
		node := splitNode(18, 3, nil)
		out, err := opSplit(node, []tensor.Tensor{x(6), int64s(1, 2, 3)})
		if err != nil {
			t.Fatalf("opSplit: %v", err)
		}
		if len(out) != 3 || !out[0].Shape().Equal(tensor.Shape{1}) || !out[1].Shape().Equal(tensor.Shape{2}) || !out[2].Shape().Equal(tensor.Shape{3}) {
			t.Fatalf("unexpected shapes: %v %v %v", out[0].Shape(), out[1].Shape(), out[2].Shape())
		}
		if got := opset18ConcatFloat(out); !reflect.DeepEqual(got, []float32{1, 2, 3, 4, 5, 6}) {
			t.Fatalf("data = %v", got)
		}
	})

	t.Run("valid_zero_split", func(t *testing.T) {
		node := splitNode(18, 2, nil)
		out, err := opSplit(node, []tensor.Tensor{x(3), int64s(0, 3)})
		if err != nil {
			t.Fatalf("opSplit: %v", err)
		}
		if len(out) != 2 || !out[0].Shape().Equal(tensor.Shape{0}) || !out[1].Shape().Equal(tensor.Shape{3}) {
			t.Fatalf("unexpected shapes: %v %v", out[0].Shape(), out[1].Shape())
		}
	})

	t.Run("valid_split_attribute_old_version", func(t *testing.T) {
		node := splitNode(11, 2, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{1, 3}}})
		out, err := opSplit(node, []tensor.Tensor{x(4)})
		if err != nil {
			t.Fatalf("opSplit: %v", err)
		}
		if len(out) != 2 || !out[0].Shape().Equal(tensor.Shape{1}) || !out[1].Shape().Equal(tensor.Shape{3}) {
			t.Fatalf("unexpected shapes: %v %v", out[0].Shape(), out[1].Shape())
		}
	})

	t.Run("invalid_split_inputs", func(t *testing.T) {
		cases := []struct {
			name string
			node *ir.Node
			x    *tensor.Dense[float32]
			in   tensor.Tensor
		}{
			{"length_mismatch", splitNode(18, 3, nil), x(6), int64s(2, 2)},
			{"sum_mismatch", splitNode(18, 2, nil), x(6), int64s(2, 2)},
			{"negative_size", splitNode(18, 2, nil), x(2), int64s(-1, 3)},
			{"empty_split_input", splitNode(18, 2, nil), x(6), emptyInt64()},
			{"wrong_type", splitNode(18, 2, nil), x(6), opset18FloatTensor(tensor.Shape{2}, 2, 4)},
			{"split_input_with_num_outputs", splitNode(18, 3, map[string]ir.AttrValue{"num_outputs": opset18Int(3)}), x(6), int64s(2, 2, 2)},
			{"split_attr_length_mismatch", splitNode(11, 3, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{2, 2}}}), x(6), nil},
			{"split_attr_sum_mismatch", splitNode(11, 2, map[string]ir.AttrValue{"split": ir.AttrInts{Value: []int64{2, 2}}}), x(6), nil},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				inputs := []tensor.Tensor{tc.x}
				if tc.in != nil {
					inputs = append(inputs, tc.in)
				}
				if _, err := opSplit(tc.node, inputs); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})

	t.Run("v17_split_input_with_num_outputs_attr_ignored", func(t *testing.T) {
		// v17：num_outputs 属性无效（旧实现忽略）；split 输入仍按旧语义生效。
		node := splitNode(17, 2, map[string]ir.AttrValue{"num_outputs": opset18Int(2)})
		out, err := opSplit(node, []tensor.Tensor{x(6), int64s(2, 4)})
		if err != nil {
			t.Fatalf("v17 opSplit: %v", err)
		}
		if len(out) != 2 || !out[0].Shape().Equal(tensor.Shape{2}) || !out[1].Shape().Equal(tensor.Shape{4}) {
			t.Fatalf("unexpected shapes: %v %v", out[0].Shape(), out[1].Shape())
		}
	})
}

// ---- Cast: uint8 目标 / f64→int8 / bool 归一化 ----

// TestCastTypeMatrixExtensions 验证 Cast 类型矩阵补齐：
// 目标 UINT8（2）支持全部现有源类型；f64→INT8 支持且带饱和；BOOL 目标把非 0 归一化为 1；
// CastLike 到 uint8 走同一矩阵。
func TestCastTypeMatrixExtensions(t *testing.T) {
	cast := func(to int64, in tensor.Tensor) (tensor.Tensor, error) {
		out, err := opCast(opset18Node("Cast", 13, map[string]ir.AttrValue{"to": opset18Int(to)}, 1), []tensor.Tensor{in})
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}

	t.Run("f32_to_uint8_saturate", func(t *testing.T) {
		in := opset18FloatTensor(tensor.Shape{6}, -1.5, 0, 2.9, 255.9, 300, 127)
		out, err := cast(2, in)
		if err != nil {
			t.Fatalf("Cast f32->uint8: %v", err)
		}
		want := []uint8{0, 0, 2, 255, 255, 127}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("f64_to_uint8_saturate", func(t *testing.T) {
		in := tensor.NewDense[float64](tensor.Shape{4}, []float64{-3.2, 1.9, 255.0, 256.1})
		out, err := cast(2, in)
		if err != nil {
			t.Fatalf("Cast f64->uint8: %v", err)
		}
		want := []uint8{0, 1, 255, 255}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("int_to_uint8", func(t *testing.T) {
		cases := []struct {
			name string
			in   tensor.Tensor
			want []uint8
		}{
			{"int32", tensor.NewDense[int32](tensor.Shape{3}, []int32{0, 7, 255}), []uint8{0, 7, 255}},
			{"int64", tensor.NewDense[int64](tensor.Shape{2}, []int64{0, 9}), []uint8{0, 9}},
			{"int8", tensor.NewDense[int8](tensor.Shape{2}, []int8{0, 5}), []uint8{0, 5}},
			{"uint8", tensor.NewDense[uint8](tensor.Shape{2}, []uint8{3, 200}), []uint8{3, 200}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				out, err := cast(2, tc.in)
				if err != nil {
					t.Fatalf("Cast %s->uint8: %v", tc.name, err)
				}
				if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("data = %v, want %v", got, tc.want)
				}
			})
		}
	})

	t.Run("f64_to_int8_saturate", func(t *testing.T) {
		in := tensor.NewDense[float64](tensor.Shape{6}, []float64{-200.0, -1.9, 0, 1.9, 127.9, 300.0})
		out, err := cast(3, in)
		if err != nil {
			t.Fatalf("Cast f64->int8: %v", err)
		}
		want := []int8{-128, -1, 0, 1, 127, 127}
		if got := out.(*tensor.Dense[int8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("cast_to_bool_normalizes", func(t *testing.T) {
		// bool 运行时用 uint8 表示；非 0 必须归一化为 1。
		in := tensor.NewDense[uint8](tensor.Shape{3}, []uint8{0, 2, 255})
		out, err := cast(9, in)
		if err != nil {
			t.Fatalf("Cast uint8->bool: %v", err)
		}
		want := []uint8{0, 1, 1}
		if got := out.(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("castlike_uint8_target", func(t *testing.T) {
		in := opset18FloatTensor(tensor.Shape{3}, -1.5, 2.9, 300)
		target := tensor.NewDense[uint8](tensor.Shape{1}, []uint8{0})
		out, err := opCastLike(opset18Node("CastLike", 15, nil, 1), []tensor.Tensor{in, target})
		if err != nil {
			t.Fatalf("CastLike->uint8: %v", err)
		}
		want := []uint8{0, 2, 255}
		if got := out[0].(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("v13_uint8_target_works", func(t *testing.T) {
		// UINT8 目标不依赖新 opset；v13 同样可用，确认旧版本行为未被破坏。
		in := opset18FloatTensor(tensor.Shape{3}, 1.9, 2, 255)
		out, err := opCast(opset18Node("Cast", 13, map[string]ir.AttrValue{"to": opset18Int(2)}, 1), []tensor.Tensor{in})
		if err != nil {
			t.Fatalf("Cast v13->uint8: %v", err)
		}
		want := []uint8{1, 2, 255}
		if got := out[0].(*tensor.Dense[uint8]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})
}

// TestSplitNumOutputsExceedsAxisOpset18 验证 num_outputs > axis size 的 ONNX 参考行为：
// 前 axisSize 块各 1，其余块为 0（与 onnx.reference 一致）；旧版本 v17 仍按旧兼容路径
// 把余数放到末块（旧行为不变）。
func TestSplitNumOutputsExceedsAxisOpset18(t *testing.T) {
	newX := func(n int) *tensor.Dense[float32] {
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(i + 1)
		}
		return tensor.NewDense[float32](tensor.Shape{n}, data)
	}
	run := func(version int64, axisSize, nOut int) ([]tensor.Tensor, error) {
		node := opset18Node("Split", version, map[string]ir.AttrValue{
			"axis":        opset18Int(0),
			"num_outputs": opset18Int(int64(nOut)),
		}, nOut)
		return opSplit(node, []tensor.Tensor{newX(axisSize)})
	}
	shapeList := func(outs []tensor.Tensor) []int {
		got := make([]int, len(outs))
		for i, o := range outs {
			got[i] = o.Shape()[0]
		}
		return got
	}
	concat := func(outs []tensor.Tensor) []float32 {
		got := []float32{}
		for _, o := range outs {
			got = append(got, o.(*tensor.Dense[float32]).Data()...)
		}
		return got
	}

	cases := []struct {
		name     string
		axisSize int
		nOut     int
		want     []int
	}{
		{"2_into_3", 2, 3, []int{1, 1, 0}},
		{"2_into_4", 2, 4, []int{1, 1, 0, 0}},
		{"1_into_3", 1, 3, []int{1, 0, 0}},
		{"3_into_5", 3, 5, []int{1, 1, 1, 0, 0}},
		{"0_into_2", 0, 2, []int{0, 0}},
	}
	for _, tc := range cases {
		t.Run("v18_"+tc.name, func(t *testing.T) {
			out, err := run(18, tc.axisSize, tc.nOut)
			if err != nil {
				t.Fatalf("Split: %v", err)
			}
			if got := shapeList(out); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("split sizes = %v, want %v", got, tc.want)
			}
			wantData := make([]float32, tc.axisSize)
			for i := range wantData {
				wantData[i] = float32(i + 1)
			}
			if got := concat(out); !reflect.DeepEqual(got, wantData) {
				t.Fatalf("concatenated split data = %v, want %v", got, wantData)
			}
		})
	}

	t.Run("v17_old_semantics_preserved", func(t *testing.T) {
		// v17 忽略 num_outputs：axisSize=2, nOut=3 → splitSize=0，余数 2 加到末块 → [0,0,2]。
		out, err := run(17, 2, 3)
		if err != nil {
			t.Fatalf("v17 Split: %v", err)
		}
		if got := shapeList(out); !reflect.DeepEqual(got, []int{0, 0, 2}) {
			t.Fatalf("v17 split sizes = %v, want [0 0 2] (old semantics)", got)
		}
		if got := concat(out); !reflect.DeepEqual(got, []float32{1, 2}) {
			t.Fatalf("v17 data = %v, want [1 2]", got)
		}
	})
}
