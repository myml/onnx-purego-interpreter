package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestGroupNormalizationValidation 验证 GroupNormalization 的形态/类型/num_groups/stash_type 校验：
//   - opset 18-20：scale/bias 必须为 [num_groups]；
//   - opset 21+：scale/bias 必须为 [C]；stash_type 自 opset 21 引入，仅支持 1；
//   - num_groups 必填且 >0、C 可被整除；类型仅支持 float32 且三输入一致；
//   - [num_groups] 的 scale/bias 按组正确应用（非均匀值，与 ORT 对齐）。
func TestGroupNormalizationValidation(t *testing.T) {
	run := func(version int64, attrs map[string]ir.AttrValue, x, scale, bias tensor.Tensor) ([]float32, error) {
		out, err := opGroupNormalization(opset18Node("GroupNormalization", version, attrs, 1), []tensor.Tensor{x, scale, bias})
		if err != nil {
			return nil, err
		}
		return out[0].(*tensor.Dense[float32]).Data(), nil
	}
	x := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{1, 4, 1, 1}, []float32{1, 2, 3, 4})
	}
	scale2 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{2}, []float32{2, 3})
	}
	bias2 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{2}, []float32{1, -1})
	}
	scale4 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{4}, []float32{1, 2, 3, 4})
	}
	bias4 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{4}, []float32{0, 0, 0, 0})
	}
	groups2 := func() map[string]ir.AttrValue {
		return map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: 2}}
	}

	t.Run("v18_num_groups_scale_applied_per_group", func(t *testing.T) {
		got, err := run(18, groups2(), x(), scale2(), bias2())
		if err != nil {
			t.Fatalf("v18 GroupNormalization: %v", err)
		}
		// ORT：[-0.99996, 2.99996, -3.99994, 1.99994]；每个 group 的所有通道共享该组的 scale/bias。
		want := []float32{-0.9999600052833557, 2.999959945678711, -3.9999399185180664, 1.999940037727356}
		assertClose(t, "GroupNormalization v18 [num_groups] scale/bias", got, want, 1e-4)
	})

	t.Run("v21_per_channel_scale", func(t *testing.T) {
		attrs := map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: 2}, "stash_type": ir.AttrInt{Value: 1}}
		got, err := run(21, attrs, x(), scale4(), bias4())
		if err != nil {
			t.Fatalf("v21 GroupNormalization: %v", err)
		}
		// ORT：[-0.99998, 1.99996, -2.99994, 3.99992]。
		want := []float32{-0.9999799728393555, 1.999959945678711, -2.9999399185180664, 3.999919891357422}
		assertClose(t, "GroupNormalization v21 [C] scale", got, want, 1e-4)
	})

	t.Run("unknown_version_accepts_both_layouts", func(t *testing.T) {
		attrs := groups2()
		if _, err := run(0, attrs, x(), scale4(), bias4()); err != nil {
			t.Fatalf("unknown version [C]: %v", err)
		}
		got, err := run(0, attrs, x(), scale2(), bias2())
		if err != nil {
			t.Fatalf("unknown version [num_groups]: %v", err)
		}
		want := []float32{-0.9999600052833557, 2.999959945678711, -3.9999399185180664, 1.999940037727356}
		assertClose(t, "GroupNormalization unknown version [num_groups]", got, want, 1e-4)
	})

	t.Run("version_scale_shape_boundary", func(t *testing.T) {
		// v18/v20 要求 [num_groups]；v21 要求 [C]。
		if _, err := run(18, groups2(), x(), scale4(), bias4()); err == nil {
			t.Fatal("v18 scale [C]: expected error")
		}
		if _, err := run(20, groups2(), x(), scale4(), bias4()); err == nil {
			t.Fatal("v20 scale [C]: expected error")
		}
		if _, err := run(21, groups2(), x(), scale2(), bias2()); err == nil {
			t.Fatal("v21 scale [num_groups]: expected error")
		}
		// num_groups == C 时 [num_groups] 与 [C] 同形，v18/v21 都应接受。
		attrs := map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: 4}}
		if _, err := run(18, attrs, x(), scale4(), bias4()); err != nil {
			t.Fatalf("v18 num_groups==C: %v", err)
		}
		if _, err := run(21, attrs, x(), scale4(), bias4()); err != nil {
			t.Fatalf("v21 num_groups==C: %v", err)
		}
	})

	t.Run("stash_type_boundary", func(t *testing.T) {
		attrs18 := map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: 2}, "stash_type": ir.AttrInt{Value: 1}}
		if _, err := run(18, attrs18, x(), scale2(), bias2()); err == nil {
			t.Fatal("v18 stash_type: expected error")
		}
		attrs21 := map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: 2}, "stash_type": ir.AttrInt{Value: 10}}
		if _, err := run(21, attrs21, x(), scale4(), bias4()); err == nil {
			t.Fatal("v21 stash_type=10: expected error")
		}
	})

	t.Run("invalid_num_groups", func(t *testing.T) {
		for _, ng := range []int64{0, -1, 3, 5} {
			if _, err := run(18, map[string]ir.AttrValue{"num_groups": ir.AttrInt{Value: ng}}, x(), scale2(), bias2()); err == nil {
				t.Fatalf("num_groups=%d: expected error", ng)
			}
		}
		// num_groups 属性必需。
		if _, err := run(18, nil, x(), scale2(), bias2()); err == nil {
			t.Fatal("missing num_groups: expected error")
		}
	})

	t.Run("invalid_shapes_and_types", func(t *testing.T) {
		// rank < 2；C=0。
		rank1 := tensor.NewDense[float32](tensor.Shape{4}, []float32{1, 2, 3, 4})
		if _, err := run(18, groups2(), rank1, scale2(), bias2()); err == nil {
			t.Fatal("rank1 X: expected error")
		}
		c0 := tensor.NewDense[float32](tensor.Shape{1, 0, 2}, nil)
		if _, err := run(18, groups2(), c0, scale2(), bias2()); err == nil {
			t.Fatal("C=0: expected error")
		}
		// scale/bias 形状错误。
		scale3 := tensor.NewDense[float32](tensor.Shape{3}, []float32{1, 2, 3})
		if _, err := run(18, groups2(), x(), scale3, scale3); err == nil {
			t.Fatal("v18 scale len 3: expected error")
		}
		scale2D := tensor.NewDense[float32](tensor.Shape{1, 2}, []float32{1, 2})
		bias2D := tensor.NewDense[float32](tensor.Shape{1, 2}, []float32{0, 0})
		if _, err := run(18, groups2(), x(), scale2D, bias2D); err == nil {
			t.Fatal("2-D scale/bias: expected error")
		}
		if _, err := run(18, groups2(), x(), scale2(), bias4()); err == nil {
			t.Fatal("scale/bias shape mismatch: expected error")
		}
		// 类型：X f64、scale f64、bias int32、nil 输入。
		x64 := tensor.NewDense[float64](tensor.Shape{1, 4, 1, 1}, []float64{1, 2, 3, 4})
		s64 := tensor.NewDense[float64](tensor.Shape{2}, []float64{1, 1})
		b64 := tensor.NewDense[float64](tensor.Shape{2}, []float64{0, 0})
		if _, err := run(18, groups2(), x64, s64, b64); err == nil {
			t.Fatal("X float64: expected error")
		}
		if _, err := run(18, groups2(), x(), s64, b64); err == nil {
			t.Fatal("scale/bias float64: expected error")
		}
		bi32 := tensor.NewDense[int32](tensor.Shape{2}, []int32{0, 0})
		if _, err := run(18, groups2(), x(), scale2(), bi32); err == nil {
			t.Fatal("bias int32: expected error")
		}
		if _, err := opGroupNormalization(opset18Node("GroupNormalization", 18, groups2(), 1), []tensor.Tensor{x(), nil, bias2()}); err == nil {
			t.Fatal("nil scale: expected error")
		}
	})
}
