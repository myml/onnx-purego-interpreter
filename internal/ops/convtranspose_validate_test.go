package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestConvTransposeAutoPadAndOutputShape 验证 ConvTranspose 的 auto_pad / output_shape
// 校验与 ONNX/ORT 行为（通过独立包装器实现，不修改 conv.go 性能路径）：
//   - auto_pad SAME_UPPER / SAME_LOWER（含 output_padding、output_shape 组合）按公式生成 pads；
//   - auto_pad VALID 等价零 padding；
//   - output_shape 忽略显式 pads、自动反推 pads（多余 padding 放起始侧）并拒绝不可达目标；
//   - 非法 auto_pad、auto_pad 与 pads 互斥、output_shape 与 VALID 组合显式报错；
//   - 版本边界：v11 与 v18 的语义一致。
func TestConvTransposeAutoPadAndOutputShape(t *testing.T) {
	run := func(version int64, attrs map[string]ir.AttrValue, x, w tensor.Tensor) ([]float32, error) {
		out, err := opConvTranspose(opset18Node("ConvTranspose", version, attrs, 1), []tensor.Tensor{x, w})
		if err != nil {
			return nil, err
		}
		return out[0].(*tensor.Dense[float32]).Data(), nil
	}
	x2 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 2, 2}, 1, 2, 3, 4)
	}
	w3 := func() *tensor.Dense[float32] { // kernel 3x3, values 1..9
		return opset18FloatTensor(tensor.Shape{1, 1, 3, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9)
	}
	w4 := func() *tensor.Dense[float32] { // kernel 4x4, values 1..16
		return opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
	}
	w2 := func() *tensor.Dense[float32] { // kernel 2x2, values 1..4
		return opset18FloatTensor(tensor.Shape{1, 1, 2, 2}, 1, 2, 3, 4)
	}

	sameUpper := []float32{1, 2, 5, 4, 4, 5, 14, 10, 10, 14, 36, 24, 12, 15, 34, 20}
	sameLower := []float32{5, 14, 10, 12, 14, 36, 24, 30, 15, 34, 20, 24, 24, 55, 32, 36}
	valid5 := []float32{1, 2, 5, 4, 6, 4, 5, 14, 10, 12, 10, 14, 36, 24, 30, 12, 15, 34, 20, 24, 21, 24, 55, 32, 36}

	t.Run("auto_pad_same_upper", func(t *testing.T) {
		for _, version := range []int64{11, 18} {
			got, err := run(version, map[string]ir.AttrValue{
				"auto_pad": opset18String("SAME_UPPER"),
				"strides":  ir.AttrInts{Value: []int64{2, 2}},
			}, x2(), w3())
			if err != nil {
				t.Fatalf("v%d SAME_UPPER: %v", version, err)
			}
			assertClose(t, "ConvTranspose SAME_UPPER", got, sameUpper, 1e-5)
		}
	})

	t.Run("auto_pad_same_lower", func(t *testing.T) {
		got, err := run(18, map[string]ir.AttrValue{
			"auto_pad": opset18String("SAME_LOWER"),
			"strides":  ir.AttrInts{Value: []int64{2, 2}},
		}, x2(), w3())
		if err != nil {
			t.Fatalf("SAME_LOWER: %v", err)
		}
		assertClose(t, "ConvTranspose SAME_LOWER", got, sameLower, 1e-5)
	})

	t.Run("auto_pad_same_upper_output_padding", func(t *testing.T) {
		got, err := run(18, map[string]ir.AttrValue{
			"auto_pad":       opset18String("SAME_UPPER"),
			"strides":        ir.AttrInts{Value: []int64{2, 2}},
			"output_padding": ir.AttrInts{Value: []int64{1, 1}},
		}, x2(), w3())
		if err != nil {
			t.Fatalf("SAME_UPPER outpad: %v", err)
		}
		// total padding = 2*(2-1)+1+3-4 = 2 → SAME_UPPER begin=1,end=1，与 ORT 一致。
		assertClose(t, "ConvTranspose SAME_UPPER outpad", got, sameLower, 1e-5)
	})

	t.Run("auto_pad_valid", func(t *testing.T) {
		got, err := run(18, map[string]ir.AttrValue{
			"auto_pad": opset18String("VALID"),
			"strides":  ir.AttrInts{Value: []int64{2, 2}},
		}, x2(), w3())
		if err != nil {
			t.Fatalf("VALID: %v", err)
		}
		assertClose(t, "ConvTranspose VALID", got, valid5, 1e-5)
	})

	t.Run("auto_pad_notset_with_pads", func(t *testing.T) {
		want := []float32{1, 4, 4, 6, 20, 16, 9, 24, 16}
		got, err := run(18, map[string]ir.AttrValue{
			"auto_pad": opset18String("NOTSET"),
			"pads":     ir.AttrInts{Value: []int64{0, 0, 0, 0}},
		}, x2(), w2())
		if err != nil {
			t.Fatalf("NOTSET+pads: %v", err)
		}
		assertClose(t, "ConvTranspose NOTSET+pads", got, want, 1e-5)
	})

	t.Run("one_dimensional_same_upper_lower_and_valid", func(t *testing.T) {
		x1 := opset18FloatTensor(tensor.Shape{1, 1, 2}, 1, 2)
		w1 := opset18FloatTensor(tensor.Shape{1, 1, 3}, 1, 2, 3)
		cases := []struct {
			autoPad string
			want    []float32
		}{
			{"SAME_UPPER", []float32{1, 2, 5, 4}},
			{"SAME_LOWER", []float32{2, 5, 4, 6}},
			{"VALID", []float32{1, 2, 5, 4, 6}},
		}
		for _, tc := range cases {
			got, err := run(18, map[string]ir.AttrValue{
				"auto_pad": opset18String(tc.autoPad),
				"strides":  ir.AttrInts{Value: []int64{2}},
			}, x1, w1)
			if err != nil {
				t.Fatalf("1D auto_pad %s: %v", tc.autoPad, err)
			}
			assertClose(t, "ConvTranspose 1D "+tc.autoPad, got, tc.want, 1e-5)
		}
	})

	t.Run("output_shape_auto_pads", func(t *testing.T) {
		// k4 s1 input 2x2：最大输出 5x5；target 3x3 需要 total=2 → begin=1,end=1；
		// target 2x2 需要 total=3 → begin=2,end=1（多出的 padding 放起始侧，与 ORT 一致）。
		cases := []struct {
			target []int64
			want   []float32
		}{
			{[]int64{3, 3}, []float32{26, 36, 46, 66, 76, 86, 106, 116, 126}},
			{[]int64{2, 2}, []float32{76, 86, 116, 126}},
		}
		for _, tc := range cases {
			got, err := run(18, map[string]ir.AttrValue{
				"output_shape": ir.AttrInts{Value: tc.target},
			}, x2(), w4())
			if err != nil {
				t.Fatalf("output_shape %v: %v", tc.target, err)
			}
			assertClose(t, "ConvTranspose output_shape", got, tc.want, 1e-5)
		}
	})

	t.Run("output_shape_ignores_pads", func(t *testing.T) {
		// 显式 pads 与 output_shape 同时出现时 pads 被忽略（ORT 行为）。
		want := []float32{1, 4, 4, 6, 20, 16, 9, 24, 16}
		got, err := run(18, map[string]ir.AttrValue{
			"output_shape": ir.AttrInts{Value: []int64{3, 3}},
			"pads":         ir.AttrInts{Value: []int64{1, 1, 1, 1}},
		}, x2(), w2())
		if err != nil {
			t.Fatalf("output_shape+pads: %v", err)
		}
		assertClose(t, "ConvTranspose output_shape ignores pads", got, want, 1e-5)
	})

	t.Run("output_shape_with_auto_pad_same", func(t *testing.T) {
		got, err := run(18, map[string]ir.AttrValue{
			"auto_pad":     opset18String("SAME_UPPER"),
			"strides":      ir.AttrInts{Value: []int64{2, 2}},
			"output_shape": ir.AttrInts{Value: []int64{4, 4}},
		}, x2(), w3())
		if err != nil {
			t.Fatalf("output_shape+auto_pad: %v", err)
		}
		assertClose(t, "ConvTranspose output_shape+auto_pad", got, sameUpper, 1e-5)
	})

	t.Run("errors", func(t *testing.T) {
		x := x2()
		cases := []struct {
			name  string
			attrs map[string]ir.AttrValue
			w     tensor.Tensor
		}{
			{"invalid_auto_pad", map[string]ir.AttrValue{"auto_pad": opset18String("BOGUS")}, w3()},
			{"same_upper_with_pads", map[string]ir.AttrValue{"auto_pad": opset18String("SAME_UPPER"), "pads": ir.AttrInts{Value: []int64{0, 0, 0, 0}}}, w3()},
			{"valid_with_pads", map[string]ir.AttrValue{"auto_pad": opset18String("VALID"), "pads": ir.AttrInts{Value: []int64{0, 0, 0, 0}}}, w3()},
			{"valid_with_output_shape", map[string]ir.AttrValue{"auto_pad": opset18String("VALID"), "output_shape": ir.AttrInts{Value: []int64{3, 3}}}, w3()},
			{"output_shape_infeasible", map[string]ir.AttrValue{"output_shape": ir.AttrInts{Value: []int64{5, 5}}}, w2()},
			{"output_shape_wrong_length", map[string]ir.AttrValue{"output_shape": ir.AttrInts{Value: []int64{3}}}, w2()},
			{"output_shape_nonpositive", map[string]ir.AttrValue{"output_shape": ir.AttrInts{Value: []int64{0, 3}}}, w2()},
			{"same_upper_infeasible_k1_s2", map[string]ir.AttrValue{"auto_pad": opset18String("SAME_UPPER"), "strides": ir.AttrInts{Value: []int64{2, 2}}}, opset18FloatTensor(tensor.Shape{1, 1, 1, 1}, 1)},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := run(18, tc.attrs, x, tc.w); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})

	t.Run("make_conv_transpose_rejects_invalid", func(t *testing.T) {
		fn := makeConvTranspose(nil)
		node := opset18Node("ConvTranspose", 18, map[string]ir.AttrValue{"auto_pad": opset18String("BOGUS")}, 1)
		if _, err := fn(node, []tensor.Tensor{x2(), w2()}); err == nil {
			t.Fatal("makeConvTranspose: expected error")
		}
	})
}
