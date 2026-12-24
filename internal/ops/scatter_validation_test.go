package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestScatterElementsReductionAndValidation 验证 ScatterElements 的 reduction 版本/取值、
// 索引类型（int32/int64）、负索引、索引越界、axis/shape 校验以及越界错误。
func TestScatterElementsReductionAndValidation(t *testing.T) {
	run := func(version int64, axis int64, reduction string, data, indices, updates tensor.Tensor) (tensor.Tensor, error) {
		attrs := map[string]ir.AttrValue{"axis": opset18Int(axis)}
		if reduction != "" {
			attrs["reduction"] = opset18String(reduction)
		}
		out, err := opScatterElements(opset18Node("ScatterElements", version, attrs, 1), []tensor.Tensor{data, indices, updates})
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}
	data2 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{2, 2}, []float32{1, 2, 3, 4})
	}
	indices2 := func() *tensor.Dense[int64] {
		return tensor.NewDense[int64](tensor.Shape{2, 2}, []int64{0, 0, 1, 0})
	}
	updates2 := func() *tensor.Dense[float32] {
		return tensor.NewDense[float32](tensor.Shape{2, 2}, []float32{10, 20, 30, 40})
	}

	reductions := []struct {
		reduction string
		want      []float32
	}{
		{"none", []float32{20, 2, 40, 30}},
		{"add", []float32{31, 2, 43, 34}},
		{"mul", []float32{200, 2, 120, 120}},
		{"min", []float32{1, 2, 3, 4}},
		{"max", []float32{20, 2, 40, 30}},
	}
	for _, tc := range reductions {
		t.Run("v18_reduction_"+tc.reduction, func(t *testing.T) {
			out, err := run(18, 1, tc.reduction, data2(), indices2(), updates2())
			if err != nil {
				t.Fatalf("opScatterElements: %v", err)
			}
			if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("data = %v, want %v", got, tc.want)
			}
		})
	}

	t.Run("v16_reduction_add_ok", func(t *testing.T) {
		out, err := run(16, 1, "add", data2(), indices2(), updates2())
		if err != nil {
			t.Fatalf("v16 add: %v", err)
		}
		if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{31, 2, 43, 34}) {
			t.Fatalf("data = %v", got)
		}
	})

	t.Run("int32_indices_and_negative", func(t *testing.T) {
		data := tensor.NewDense[float32](tensor.Shape{2, 3}, []float32{1, 2, 3, 4, 5, 6})
		indices := tensor.NewDense[int32](tensor.Shape{2, 1}, []int32{1, -1})
		updates := tensor.NewDense[float32](tensor.Shape{2, 1}, []float32{9, 8})
		out, err := run(18, 1, "", data, indices, updates)
		if err != nil {
			t.Fatalf("int32 negative indices: %v", err)
		}
		if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{1, 9, 3, 4, 5, 8}) {
			t.Fatalf("data = %v", got)
		}
	})

	t.Run("invalid_reduction_versions_and_value", func(t *testing.T) {
		cases := []struct {
			name      string
			version   int64
			reduction string
		}{
			{"attr_v13", 13, "add"},
			{"attr_v13_none", 13, "none"},
			{"max_v17", 17, "max"},
			{"min_v17", 17, "min"},
			{"bogus_v18", 18, "bogus"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := run(tc.version, 1, tc.reduction, data2(), indices2(), updates2()); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})

	t.Run("invalid_axis_indices_shapes_and_types", func(t *testing.T) {
		data := data2()
		idx := indices2()
		upd := updates2()
		// 越界正/负索引（axis=1，dim=2）。
		outOfRangePos := tensor.NewDense[int64](tensor.Shape{2, 2}, []int64{0, 0, 2, 0})
		if _, err := run(18, 1, "", data, outOfRangePos, upd); err == nil {
			t.Fatal("positive out-of-range index: expected error")
		}
		outOfRangeNeg := tensor.NewDense[int64](tensor.Shape{2, 2}, []int64{0, 0, -3, 0})
		if _, err := run(18, 1, "", data, outOfRangeNeg, upd); err == nil {
			t.Fatal("negative out-of-range index: expected error")
		}
		// axis 越界。
		if _, err := run(18, 2, "", data, idx, upd); err == nil {
			t.Fatal("axis=2: expected error")
		}
		if _, err := run(18, -3, "", data, idx, upd); err == nil {
			t.Fatal("axis=-3: expected error")
		}
		// indices rank 与 data 不同。
		rank1 := tensor.NewDense[int64](tensor.Shape{2}, []int64{0, 1})
		updRank1 := tensor.NewDense[float32](tensor.Shape{2}, []float32{9, 8})
		if _, err := run(18, 1, "", data, rank1, updRank1); err == nil {
			t.Fatal("indices rank mismatch: expected error")
		}
		// updates shape 与 indices 不一致。
		badUpdates := tensor.NewDense[float32](tensor.Shape{2}, []float32{9, 8})
		if _, err := run(18, 1, "", data, idx, badUpdates); err == nil {
			t.Fatal("updates shape mismatch: expected error")
		}
		// 非 axis 维 indices 超出 data。
		bigIndices := tensor.NewDense[int64](tensor.Shape{3, 1}, []int64{0, 0, 0})
		bigUpdates := tensor.NewDense[float32](tensor.Shape{3, 1}, []float32{1, 2, 3})
		if _, err := run(18, 1, "", data, bigIndices, bigUpdates); err == nil {
			t.Fatal("non-axis indices dim > data dim: expected error")
		}
		// indices 类型不支持。
		floatIdx := opset18FloatTensor(tensor.Shape{2, 2}, 0, 0, 1, 0)
		if _, err := run(18, 1, "", data, floatIdx, upd); err == nil {
			t.Fatal("float indices: expected error")
		}
		// updates 类型与 data 不一致。
		intUpd := tensor.NewDense[int32](tensor.Shape{2, 2}, []int32{1, 2, 3, 4})
		if _, err := run(18, 1, "", data, idx, intUpd); err == nil {
			t.Fatal("updates dtype mismatch: expected error")
		}
	})
}

// TestScatterNDReductionValidation 验证 ScatterND 的 reduction 版本/取值校验与行为。
func TestScatterNDReductionValidation(t *testing.T) {
	data := tensor.NewDense[float32](tensor.Shape{3}, []float32{1, 2, 3})
	indices := tensor.NewDense[int64](tensor.Shape{2, 1}, []int64{0, 2})
	updates := tensor.NewDense[float32](tensor.Shape{2}, []float32{10, 20})
	run := func(version int64, reduction string) (tensor.Tensor, error) {
		attrs := map[string]ir.AttrValue{}
		if reduction != "" {
			attrs["reduction"] = opset18String(reduction)
		}
		out, err := opScatterND(opset18Node("ScatterND", version, attrs, 1), []tensor.Tensor{data, indices, updates})
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}
	t.Run("v18_add_and_max", func(t *testing.T) {
		out, err := run(18, "add")
		if err != nil {
			t.Fatalf("add: %v", err)
		}
		if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{11, 2, 23}) {
			t.Fatalf("add data = %v", got)
		}
		out, err = run(18, "max")
		if err != nil {
			t.Fatalf("max: %v", err)
		}
		if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{10, 2, 20}) {
			t.Fatalf("max data = %v", got)
		}
	})
	t.Run("v16_add_ok", func(t *testing.T) {
		out, err := run(16, "add")
		if err != nil {
			t.Fatalf("v16 add: %v", err)
		}
		if got := out.(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, []float32{11, 2, 23}) {
			t.Fatalf("data = %v", got)
		}
	})
	t.Run("version_and_value_errors", func(t *testing.T) {
		cases := []struct {
			name      string
			version   int64
			reduction string
		}{
			{"attr_v13", 13, "add"},
			{"attr_v13_none", 13, "none"},
			{"max_v17", 17, "max"},
			{"min_v17", 17, "min"},
			{"bogus_v18", 18, "bogus"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := run(tc.version, tc.reduction); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})
}
