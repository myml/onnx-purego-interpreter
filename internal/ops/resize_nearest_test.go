package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestResizeNearestModeTieRules 验证 nearest_mode 的半点 tie 规则（对齐 ONNX/ORT）：
//   - 默认与 round_prefer_floor：坐标 frac == 0.5 时取 floor（较小下标）；
//   - round_prefer_ceil：frac == 0.5 时取 ceil（较大下标）；
//   - floor / ceil：直接向下/向上取整；
//   - Resize-10 无 nearest_mode 属性，nearest 等价 floor（asymmetric 坐标）；
//   - Upsample-9 与 Resize-10 相同（asymmetric + floor）；
//   - v18 的 nearest_mode 属性被正确采用（对比 v10 忽略该属性）。
func TestResizeNearestModeTieRules(t *testing.T) {
	x := opset18FloatTensor(tensor.Shape{1, 1, 2, 2}, 1, 2, 3, 4)
	nearestAttrs := func(coord, nearestMode string) map[string]ir.AttrValue {
		attrs := map[string]ir.AttrValue{
			"mode":                           opset18String("nearest"),
			"coordinate_transformation_mode": opset18String(coord),
		}
		if nearestMode != "" {
			attrs["nearest_mode"] = opset18String(nearestMode)
		}
		return attrs
	}
	runSizes := func(version int64, coord, nm string, sizes []int64) []float32 {
		node := opset18Node("Resize", version, nearestAttrs(coord, nm), 1)
		out, err := resizeRun(t, node, x, nil, sizes)
		if err != nil {
			t.Fatalf("opResize v%d coord=%s nearest_mode=%q: %v", version, coord, nm, err)
		}
		return out.Data()
	}

	// half_pixel：2→3 的坐标为 -1/6, 0.5, 7/6；中间点恰为 .5。
	t.Run("half_pixel_default_prefers_floor", func(t *testing.T) {
		want := []float32{1, 1, 2, 1, 1, 2, 3, 3, 4}
		if got := runSizes(18, "half_pixel", "", []int64{1, 1, 3, 3}); !reflect.DeepEqual(got, want) {
			t.Fatalf("default data = %v, want %v", got, want)
		}
		if got := runSizes(18, "half_pixel", "round_prefer_floor", []int64{1, 1, 3, 3}); !reflect.DeepEqual(got, want) {
			t.Fatalf("round_prefer_floor data = %v, want %v", got, want)
		}
		if got := runSizes(18, "half_pixel", "floor", []int64{1, 1, 3, 3}); !reflect.DeepEqual(got, want) {
			t.Fatalf("floor data = %v, want %v", got, want)
		}
	})

	t.Run("half_pixel_round_prefer_ceil", func(t *testing.T) {
		want := []float32{1, 2, 2, 3, 4, 4, 3, 4, 4}
		if got := runSizes(18, "half_pixel", "round_prefer_ceil", []int64{1, 1, 3, 3}); !reflect.DeepEqual(got, want) {
			t.Fatalf("round_prefer_ceil data = %v, want %v", got, want)
		}
		if got := runSizes(18, "half_pixel", "ceil", []int64{1, 1, 3, 3}); !reflect.DeepEqual(got, want) {
			t.Fatalf("ceil data = %v, want %v", got, want)
		}
	})

	// asymmetric：2→4 的坐标为 0, 0.5, 1, 1.5；0.5 与 1.5 都是 tie。
	t.Run("asymmetric_tie_rules", func(t *testing.T) {
		wantFloor := []float32{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}
		if got := runSizes(18, "asymmetric", "round_prefer_floor", []int64{1, 1, 4, 4}); !reflect.DeepEqual(got, wantFloor) {
			t.Fatalf("round_prefer_floor data = %v, want %v", got, wantFloor)
		}
		wantCeil := []float32{1, 2, 2, 2, 3, 4, 4, 4, 3, 4, 4, 4, 3, 4, 4, 4}
		if got := runSizes(18, "asymmetric", "round_prefer_ceil", []int64{1, 1, 4, 4}); !reflect.DeepEqual(got, wantCeil) {
			t.Fatalf("round_prefer_ceil data = %v, want %v", got, wantCeil)
		}
	})

	// Resize-10：nearest 无 nearest_mode 属性，等价 asymmetric + floor；scale 2.5 输出 5x5。
	t.Run("resize10_nearest_floor_fractional_scale", func(t *testing.T) {
		node := opset18Node("Resize", 10, map[string]ir.AttrValue{"mode": opset18String("nearest")}, 1)
		out, err := resizeRun(t, node, x, []float32{1, 1, 2.5, 2.5}, nil)
		if err != nil {
			t.Fatalf("Resize-10 nearest: %v", err)
		}
		want := []float32{1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 3, 3, 3, 4, 4}
		if !out.Shape().Equal(tensor.Shape{1, 1, 5, 5}) {
			t.Fatalf("shape = %v, want [1 1 5 5]", out.Shape())
		}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("Resize-10 nearest data = %v, want %v", got, want)
		}
	})

	// 版本边界：v10 忽略 nearest_mode 属性（旧行为 floor）；v18 采用 round_prefer_ceil。
	t.Run("v10_ignores_nearest_mode_attr_v18_honors", func(t *testing.T) {
		// v10 scale 2.0 asymmetric 坐标 0,0.5,1,1.5 → floor 下标 [0,0,1,1]。
		v10Node := opset18Node("Resize", 10, map[string]ir.AttrValue{
			"mode":         opset18String("nearest"),
			"nearest_mode": opset18String("round_prefer_ceil"),
		}, 1)
		out10, err := resizeRun(t, v10Node, x, []float32{1, 1, 2, 2}, nil)
		if err != nil {
			t.Fatalf("v10 nearest: %v", err)
		}
		wantFloor := []float32{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}
		if got := out10.Data(); !reflect.DeepEqual(got, wantFloor) {
			t.Fatalf("v10 should ignore nearest_mode: got %v want %v", got, wantFloor)
		}
		wantCeil := []float32{1, 2, 2, 2, 3, 4, 4, 4, 3, 4, 4, 4, 3, 4, 4, 4}
		if got := runSizes(18, "asymmetric", "round_prefer_ceil", []int64{1, 1, 4, 4}); !reflect.DeepEqual(got, wantCeil) {
			t.Fatalf("v18 nearest_mode round_prefer_ceil: got %v want %v", got, wantCeil)
		}
	})

	// Upsample-9 与 Resize-10 一致：asymmetric + floor；scale 2.5 输出 5x5。
	t.Run("upsample9_nearest_fractional_scale", func(t *testing.T) {
		node := opset18Node("Upsample", 9, map[string]ir.AttrValue{"mode": opset18String("nearest")}, 1)
		scales := tensor.NewDense[float32](tensor.Shape{4}, []float32{1, 1, 2.5, 2.5})
		out, err := opUpsample(node, []tensor.Tensor{x, scales})
		if err != nil {
			t.Fatalf("Upsample: %v", err)
		}
		want := []float32{1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 3, 3, 3, 4, 4}
		if got := out[0].(*tensor.Dense[float32]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("Upsample-9 nearest data = %v, want %v", got, want)
		}
	})

	t.Run("invalid_nearest_mode_rejected_v11plus", func(t *testing.T) {
		node := opset18Node("Resize", 18, nearestAttrs("half_pixel", "bogus"), 1)
		if _, err := resizeRun(t, node, x, nil, []int64{1, 1, 3, 3}); err == nil {
			t.Fatal("invalid nearest_mode v18: expected error")
		}
	})
}
