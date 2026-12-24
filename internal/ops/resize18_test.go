package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// resizeRun 以版本对应的输入布局调用 opResize：Resize-10 为 (X, scales)，
// Resize-11+ 为 (X, roi, scales, sizes)。scales/sizes 二选一。
func resizeRun(t *testing.T, node *ir.Node, x *tensor.Dense[float32], scales []float32, sizes []int64) (*tensor.Dense[float32], error) {
	t.Helper()
	var inputs []tensor.Tensor
	if node.OpsetVersion > 0 && node.OpsetVersion <= 10 {
		if scales == nil {
			t.Fatal("Resize-10 test requires scales")
		}
		inputs = []tensor.Tensor{x, tensor.NewDense[float32](tensor.Shape{len(scales)}, scales)}
	} else if sizes != nil {
		inputs = []tensor.Tensor{x, nil, nil, tensor.NewDense[int64](tensor.Shape{len(sizes)}, sizes)}
	} else if scales != nil {
		inputs = []tensor.Tensor{x, nil, tensor.NewDense[float32](tensor.Shape{len(scales)}, scales), nil}
	} else {
		inputs = []tensor.Tensor{x}
	}
	out, err := opResize(node, inputs)
	if err != nil {
		return nil, err
	}
	return out[0].(*tensor.Dense[float32]), nil
}

// TestResizeNon4DLinearCubic 验证非 4D（2D/1D）的 linear/cubic 不再退化为 nearest：
// 2D linear 在 Resize-10（scales、默认 asymmetric）与 Resize-11+（sizes、默认 half_pixel）
// 都得到正确双线性结果；2D cubic 自 opset 11 起正确；v10 使用 cubic 明确报错。
func TestResizeNon4DLinearCubic(t *testing.T) {
	x2 := opset18FloatTensor(tensor.Shape{2, 2}, 1, 2, 4, 5)

	t.Run("2d_linear_v10_scales_asymmetric", func(t *testing.T) {
		node := opset18Node("Resize", 10, map[string]ir.AttrValue{"mode": opset18String("linear")}, 1)
		out, err := resizeRun(t, node, x2, []float32{2, 2}, nil)
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1, 1.5, 2, 2, 2.5, 3, 3.5, 3.5, 4, 4.5, 5, 5, 4, 4.5, 5, 5}
		if !out.Shape().Equal(tensor.Shape{4, 4}) {
			t.Fatalf("shape = %v, want [4 4]", out.Shape())
		}
		assertClose(t, "Resize 2D linear v10", out.Data(), want, 1e-6)
	})

	t.Run("2d_linear_v11_sizes_half_pixel", func(t *testing.T) {
		want := []float32{1, 1.25, 1.75, 2, 1.75, 2, 2.5, 2.75, 3.25, 3.5, 4, 4.25, 4, 4.25, 4.75, 5}
		for _, version := range []int64{11, 18} {
			node := opset18Node("Resize", version, map[string]ir.AttrValue{"mode": opset18String("linear")}, 1)
			out, err := resizeRun(t, node, x2, nil, []int64{4, 4})
			if err != nil {
				t.Fatalf("v%d opResize: %v", version, err)
			}
			if !out.Shape().Equal(tensor.Shape{4, 4}) {
				t.Fatalf("v%d shape = %v, want [4 4]", version, out.Shape())
			}
			assertClose(t, "Resize 2D linear", out.Data(), want, 1e-5)
		}
	})

	t.Run("2d_cubic_v11_and_v18", func(t *testing.T) {
		want := []float32{0.652778, 1.239584, 1.826390, 2.413196, 3.0, 3.586808, 4.173614, 4.760419, 5.347227}
		for _, version := range []int64{11, 18} {
			node := opset18Node("Resize", version, map[string]ir.AttrValue{"mode": opset18String("cubic")}, 1)
			out, err := resizeRun(t, node, x2, nil, []int64{3, 3})
			if err != nil {
				t.Fatalf("v%d opResize cubic: %v", version, err)
			}
			if !out.Shape().Equal(tensor.Shape{3, 3}) {
				t.Fatalf("v%d shape = %v, want [3 3]", version, out.Shape())
			}
			assertClose(t, "Resize 2D cubic", out.Data(), want, 1e-5)
		}
	})

	t.Run("cubic_v10_rejected", func(t *testing.T) {
		node := opset18Node("Resize", 10, map[string]ir.AttrValue{"mode": opset18String("cubic")}, 1)
		if _, err := resizeRun(t, node, x2, []float32{2, 2}, nil); err == nil {
			t.Fatal("Resize v10 cubic: expected error")
		}
	})
}

// TestResizeAxesOpset18 验证 Resize-18 axes 属性（ONNX 中 axes 是属性，不是输入）：
// 仅重采样指定轴、支持负轴/任意子集、与 scales/sizes 的长度对应；非法输入显式报错；
// opset 17 忽略 axes（旧行为不变）。
func TestResizeAxesOpset18(t *testing.T) {
	x4 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 2, 2, 2}, 1, 2, 3, 4, 5, 6, 7, 8)
	}
	linearAttrs := func(extra map[string]ir.AttrValue) map[string]ir.AttrValue {
		attrs := map[string]ir.AttrValue{"mode": opset18String("linear")}
		for k, v := range extra {
			attrs[k] = v
		}
		return attrs
	}

	t.Run("axes_subset_linear", func(t *testing.T) {
		node := opset18Node("Resize", 18, linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2}}}), 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{3})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8}
		if !out.Shape().Equal(tensor.Shape{1, 2, 3, 2}) {
			t.Fatalf("shape = %v, want [1 2 3 2]", out.Shape())
		}
		assertClose(t, "Resize axes=[2]", out.Data(), want, 1e-5)
	})

	t.Run("axes_negative_nearest", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":         opset18String("nearest"),
			"nearest_mode": opset18String("floor"),
			"axes":         ir.AttrInts{Value: []int64{-1}},
		}, 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{3})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8}
		if !out.Shape().Equal(tensor.Shape{1, 2, 2, 3}) {
			t.Fatalf("shape = %v, want [1 2 2 3]", out.Shape())
		}
		assertClose(t, "Resize axes=[-1] nearest", out.Data(), want, 1e-6)
	})

	t.Run("axes_negative_scales", func(t *testing.T) {
		x := opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
		node := opset18Node("Resize", 18, linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{-2, -1}}}), 1)
		out, err := resizeRun(t, node, x, []float32{0.5, 0.5}, nil)
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("shape = %v, want [1 1 2 2]", out.Shape())
		}
		assertClose(t, "Resize axes scales", out.Data(), []float32{3.5, 5.5, 11.5, 13.5}, 1e-5)
	})

	t.Run("invalid_axes_and_lengths", func(t *testing.T) {
		bad := []struct {
			name   string
			attrs  map[string]ir.AttrValue
			scales []float32
			sizes  []int64
		}{
			{"axis_out_of_range", linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{4}}}), nil, []int64{2}},
			{"duplicate_axis", linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2, 2}}}), nil, []int64{2, 3}},
			{"sizes_len_mismatch", linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2, 3}}}), nil, []int64{2}},
			{"scales_len_mismatch", linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2, 3}}}), []float32{0.5}, nil},
		}
		for _, tc := range bad {
			t.Run(tc.name, func(t *testing.T) {
				node := opset18Node("Resize", 18, tc.attrs, 1)
				if _, err := resizeRun(t, node, x4(), tc.scales, tc.sizes); err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})

	t.Run("v17_ignores_axes", func(t *testing.T) {
		// v17：axes 属性无效并被忽略，sizes 必须是完整 rank=4；旧行为按完整 sizes 输出 2x2 空间。
		x := opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
		node := opset18Node("Resize", 17, linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2, 3}}}), 1)
		out, err := resizeRun(t, node, x, nil, []int64{1, 1, 2, 2})
		if err != nil {
			t.Fatalf("v17 opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("v17 shape = %v, want [1 1 2 2]", out.Shape())
		}
		assertClose(t, "Resize v17 ignores axes", out.Data(), []float32{3.5, 5.5, 11.5, 13.5}, 1e-5)

		// v18 相同 axes + 完整长度 sizes 不再合法：长度必须等于 len(axes)。
		node18 := opset18Node("Resize", 18, linearAttrs(map[string]ir.AttrValue{"axes": ir.AttrInts{Value: []int64{2, 3}}}), 1)
		if _, err := resizeRun(t, node18, x, nil, []int64{1, 1, 2, 2}); err == nil {
			t.Fatal("v18 axes + full-length sizes: expected length mismatch error")
		}
	})
}

// TestResizeKeepAspectRatioPolicy 验证 keep_aspect_ratio_policy 的 stretch/not_larger/not_smaller、
// half-up 取整与 axes 组合；非法策略报错；opset 17 忽略该属性。
func TestResizeKeepAspectRatioPolicy(t *testing.T) {
	x := opset18FloatTensor(tensor.Shape{1, 1, 2, 4}, 1, 2, 3, 4, 5, 6, 7, 8)
	axes := ir.AttrInts{Value: []int64{2, 3}}

	t.Run("stretch", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":                     opset18String("linear"),
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("stretch"),
		}, 1)
		out, err := resizeRun(t, node, x, nil, []int64{3, 3})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1.166667, 2.5, 3.833333, 3.166667, 4.5, 5.833333, 5.166667, 6.5, 7.833333}
		if !out.Shape().Equal(tensor.Shape{1, 1, 3, 3}) {
			t.Fatalf("shape = %v, want [1 1 3 3]", out.Shape())
		}
		assertClose(t, "Resize keep stretch", out.Data(), want, 1e-5)
	})

	t.Run("not_larger", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":                     opset18String("linear"),
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("not_larger"),
		}, 1)
		out, err := resizeRun(t, node, x, nil, []int64{3, 3})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1.833333, 3.166666, 4.5, 5.166666, 6.5, 7.833333}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 3}) {
			t.Fatalf("shape = %v, want [1 1 2 3]", out.Shape())
		}
		assertClose(t, "Resize keep not_larger", out.Data(), want, 1e-5)
	})

	t.Run("not_smaller", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":                     opset18String("linear"),
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("not_smaller"),
		}, 1)
		out, err := resizeRun(t, node, x, nil, []int64{3, 3})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{1, 1.5, 2.166667, 2.833333, 3.5, 4, 3, 3.5, 4.166667, 4.833333, 5.5, 6, 5, 5.5, 6.166667, 6.833333, 7.5, 8}
		if !out.Shape().Equal(tensor.Shape{1, 1, 3, 6}) {
			t.Fatalf("shape = %v, want [1 1 3 6]", out.Shape())
		}
		assertClose(t, "Resize keep not_smaller", out.Data(), want, 1e-5)
	})

	t.Run("invalid_policy", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":                     opset18String("linear"),
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("bogus"),
		}, 1)
		if _, err := resizeRun(t, node, x, nil, []int64{3, 3}); err == nil {
			t.Fatal("invalid keep_aspect_ratio_policy: expected error")
		}
	})

	t.Run("v17_ignores_policy", func(t *testing.T) {
		// 无 axes 的全 rank sizes [1,1,2,2]：v17 忽略策略→stretch 结果 [1,1,2,2]；
		// v18 应用 not_larger：scale=min(1,1,1,0.5)=0.5 → [1,1,1,2]。
		attrs := map[string]ir.AttrValue{
			"mode":                     opset18String("linear"),
			"keep_aspect_ratio_policy": opset18String("not_larger"),
		}
		out17, err := resizeRun(t, opset18Node("Resize", 17, attrs, 1), x, nil, []int64{1, 1, 2, 2})
		if err != nil {
			t.Fatalf("v17 opResize: %v", err)
		}
		if !out17.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("v17 shape = %v, want [1 1 2 2]", out17.Shape())
		}
		assertClose(t, "Resize v17 ignores keep policy", out17.Data(), []float32{1.5, 3.5, 5.5, 7.5}, 1e-5)

		out18, err := resizeRun(t, opset18Node("Resize", 18, attrs, 1), x, nil, []int64{1, 1, 2, 2})
		if err != nil {
			t.Fatalf("v18 opResize: %v", err)
		}
		if !out18.Shape().Equal(tensor.Shape{1, 1, 1, 2}) {
			t.Fatalf("v18 shape = %v, want [1 1 1 2]", out18.Shape())
		}
		assertClose(t, "Resize v18 keep not_larger", out18.Data(), []float32{3.5, 5.5}, 1e-5)
	})
}

// TestResizeAntialiasOpset18 验证 antialias：linear/cubic 下采样与 ONNX 参考实现一致；
// v17 忽略该属性（无 antialias）；nearest+antialias 明确报错；并覆盖 pytorch_half_pixel 与
// 其他未实现/非法选项的显式错误（exclude_outside、tf_crop_and_resize、half_pixel_symmetric 已由专门测试覆盖）。
func TestResizeAntialiasOpset18(t *testing.T) {
	x := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
	}
	axes := ir.AttrInts{Value: []int64{2, 3}}
	run := func(version int64, attrs map[string]ir.AttrValue, sizes []int64) (*tensor.Dense[float32], error) {
		return resizeRun(t, opset18Node("Resize", version, attrs, 1), x(), nil, sizes)
	}

	t.Run("linear_axes_antialias", func(t *testing.T) {
		out, err := run(18, map[string]ir.AttrValue{
			"mode":      opset18String("linear"),
			"axes":      axes,
			"antialias": opset18Int(1),
		}, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("shape = %v", out.Shape())
		}
		assertClose(t, "Resize linear antialias", out.Data(), []float32{4.125, 5.875, 11.125, 12.875}, 1e-5)
	})

	t.Run("cubic_axes_antialias", func(t *testing.T) {
		out, err := run(18, map[string]ir.AttrValue{
			"mode":      opset18String("cubic"),
			"axes":      axes,
			"antialias": opset18Int(1),
		}, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		assertClose(t, "Resize cubic antialias", out.Data(), []float32{3.451172, 5.470703, 11.529297, 13.548828}, 2e-4)
	})

	t.Run("linear_axes_no_antialias", func(t *testing.T) {
		out, err := run(18, map[string]ir.AttrValue{
			"mode": opset18String("linear"),
			"axes": axes,
		}, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		assertClose(t, "Resize linear no antialias", out.Data(), []float32{3.5, 5.5, 11.5, 13.5}, 1e-5)
	})

	t.Run("version_boundary_v17_ignores_antialias", func(t *testing.T) {
		attrs := map[string]ir.AttrValue{
			"mode":      opset18String("linear"),
			"antialias": opset18Int(1),
		}
		// 无 axes 的全 rank sizes：v17 忽略 antialias → 普通线性；v18 应用 antialias。
		out17, err := run(17, attrs, []int64{1, 1, 2, 2})
		if err != nil {
			t.Fatalf("v17 opResize: %v", err)
		}
		assertClose(t, "Resize v17 ignores antialias", out17.Data(), []float32{3.5, 5.5, 11.5, 13.5}, 1e-5)

		out18, err := run(18, attrs, []int64{1, 1, 2, 2})
		if err != nil {
			t.Fatalf("v18 opResize: %v", err)
		}
		assertClose(t, "Resize v18 antialias", out18.Data(), []float32{4.125, 5.875, 11.125, 12.875}, 1e-5)
	})

	t.Run("nearest_antialias_rejected", func(t *testing.T) {
		if _, err := run(18, map[string]ir.AttrValue{
			"mode":      opset18String("nearest"),
			"antialias": opset18Int(1),
		}, []int64{1, 1, 2, 2}); err == nil {
			t.Fatal("nearest + antialias=1: expected error")
		}
	})

	t.Run("antialias_upscale_noop", func(t *testing.T) {
		small := opset18FloatTensor(tensor.Shape{1, 1, 2, 2}, 1, 2, 3, 4)
		attrsNo := map[string]ir.AttrValue{"mode": opset18String("linear")}
		attrsAA := map[string]ir.AttrValue{"mode": opset18String("linear"), "antialias": opset18Int(1)}
		outNo, err := resizeRun(t, opset18Node("Resize", 18, attrsNo, 1), small, nil, []int64{1, 1, 4, 4})
		if err != nil {
			t.Fatalf("no antialias: %v", err)
		}
		outAA, err := resizeRun(t, opset18Node("Resize", 18, attrsAA, 1), small, nil, []int64{1, 1, 4, 4})
		if err != nil {
			t.Fatalf("antialias: %v", err)
		}
		if !reflect.DeepEqual(outNo.Data(), outAA.Data()) {
			t.Fatalf("antialias on upscale should be no-op: noAA=%v AA=%v", outNo.Data(), outAA.Data())
		}
	})

	t.Run("pytorch_half_pixel_and_1d_linear", func(t *testing.T) {
		// 1D 非 4D linear 也可用（Resize-11+）；outSize=1 时 pytorch_half_pixel 取坐标 0，half_pixel 取 1.5。
		x1 := opset18FloatTensor(tensor.Shape{4}, 1, 2, 3, 4)
		outHP, err := resizeRun(t, opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode": opset18String("linear"), "coordinate_transformation_mode": opset18String("half_pixel"),
		}, 1), x1, nil, []int64{1})
		if err != nil {
			t.Fatalf("half_pixel: %v", err)
		}
		assertClose(t, "Resize 1D half_pixel", outHP.Data(), []float32{2.5}, 1e-6)

		outPT, err := resizeRun(t, opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode": opset18String("linear"), "coordinate_transformation_mode": opset18String("pytorch_half_pixel"),
		}, 1), x1, nil, []int64{1})
		if err != nil {
			t.Fatalf("pytorch_half_pixel: %v", err)
		}
		assertClose(t, "Resize 1D pytorch_half_pixel", outPT.Data(), []float32{1}, 1e-6)
	})

	t.Run("unsupported_options_explicit_error", func(t *testing.T) {
		bad := []struct {
			name  string
			attrs map[string]ir.AttrValue
		}{
			{"invalid_coord_mode", map[string]ir.AttrValue{"mode": opset18String("linear"), "coordinate_transformation_mode": opset18String("bogus")}},
			{"invalid_mode", map[string]ir.AttrValue{"mode": opset18String("bogus")}},
		}
		for _, tc := range bad {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := run(18, tc.attrs, []int64{1, 1, 2, 2}); err == nil {
					t.Fatal("expected explicit error")
				}
			})
		}
	})
}

// TestResizeExcludeOutside 验证 exclude_outside=1：
//   - 与 cubic / linear+antialias 组合时越界采样点权重置 0 并重新归一化（与 ORT 对齐）；
//   - exclude_outside 自 Resize-11 引入：v11/v17 生效，v10 忽略该属性（旧行为不变）；
//   - 与 coordinate modes（half_pixel / asymmetric 等）组合使用现有坐标变换。
func TestResizeExcludeOutside(t *testing.T) {
	x2 := opset18FloatTensor(tensor.Shape{2, 2}, 1, 2, 4, 5)
	x4 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
	}
	axes := ir.AttrInts{Value: []int64{2, 3}}

	t.Run("cubic_2d_exclude_outside", func(t *testing.T) {
		want := []float32{0.594594, 1.195946, 1.797297, 2.398649, 3.0, 3.601351, 4.202703, 4.804054, 5.405406}
		for _, version := range []int64{11, 18} {
			node := opset18Node("Resize", version, map[string]ir.AttrValue{
				"mode":            opset18String("cubic"),
				"exclude_outside": opset18Int(1),
			}, 1)
			out, err := resizeRun(t, node, x2, nil, []int64{3, 3})
			if err != nil {
				t.Fatalf("v%d cubic exclude_outside: %v", version, err)
			}
			if !out.Shape().Equal(tensor.Shape{3, 3}) {
				t.Fatalf("v%d shape = %v, want [3 3]", version, out.Shape())
			}
			assertClose(t, "Resize cubic exclude_outside", out.Data(), want, 1e-5)
		}
	})

	t.Run("cubic_4d_axes_exclude_outside", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":            opset18String("cubic"),
			"axes":            axes,
			"exclude_outside": opset18Int(1),
		}, 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{2.857143, 5.114286, 11.885715, 14.142858}
		assertClose(t, "Resize cubic 4D exclude_outside", out.Data(), want, 1e-5)
	})

	t.Run("linear_antialias_exclude_outside", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":            opset18String("linear"),
			"axes":            axes,
			"antialias":       opset18Int(1),
			"exclude_outside": opset18Int(1),
		}, 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{4.57143, 6.142858, 10.857145, 12.428574}
		assertClose(t, "Resize linear AA exclude_outside", out.Data(), want, 1e-5)
	})

	t.Run("cubic_antialias_exclude_outside", func(t *testing.T) {
		node := opset18Node("Resize", 18, map[string]ir.AttrValue{
			"mode":            opset18String("cubic"),
			"axes":            axes,
			"antialias":       opset18Int(1),
			"exclude_outside": opset18Int(1),
		}, 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		want := []float32{3.836734, 5.70204, 11.297958, 13.163265}
		assertClose(t, "Resize cubic AA exclude_outside", out.Data(), want, 1e-5)
	})

	t.Run("v10_ignores_exclude_outside", func(t *testing.T) {
		// Resize-10 没有 exclude_outside 属性；即使模型携带也应被忽略（旧行为不变）。
		baseNode := opset18Node("Resize", 10, map[string]ir.AttrValue{"mode": opset18String("linear")}, 1)
		baseOut, err := resizeRun(t, baseNode, x2, []float32{2, 2}, nil)
		if err != nil {
			t.Fatalf("v10 baseline: %v", err)
		}
		attrNode := opset18Node("Resize", 10, map[string]ir.AttrValue{
			"mode":            opset18String("linear"),
			"exclude_outside": opset18Int(1),
		}, 1)
		attrOut, err := resizeRun(t, attrNode, x2, []float32{2, 2}, nil)
		if err != nil {
			t.Fatalf("v10 exclude_outside ignored: %v", err)
		}
		if !reflect.DeepEqual(baseOut.Data(), attrOut.Data()) {
			t.Fatalf("v10 should ignore exclude_outside: base=%v attr=%v", baseOut.Data(), attrOut.Data())
		}
	})
}

// resizeRunROI 以 (X, roi, scales, sizes) 布局调用 opResize（tf_crop_and_resize）。
func resizeRunROI(t *testing.T, node *ir.Node, x *tensor.Dense[float32], sizes []int64, roi []float32) (*tensor.Dense[float32], error) {
	t.Helper()
	inputs := []tensor.Tensor{x, tensor.NewDense[float32](tensor.Shape{len(roi)}, roi), nil, nil}
	if sizes != nil {
		inputs[3] = tensor.NewDense[int64](tensor.Shape{len(sizes)}, sizes)
	}
	out, err := opResize(node, inputs)
	if err != nil {
		return nil, err
	}
	return out[0].(*tensor.Dense[float32]), nil
}

// TestResizeTFCropAndResize 验证 tf_crop_and_resize + roi：
//   - 4D 常见场景（axes 子集/无 axes、linear/cubic/nearest、roi 映射、keep_aspect_ratio_policy）；
//   - 越界坐标输出 extrapolation_value（对齐 ONNX 参考实现；ORT 对 extrapolation 组合有差异）；
//   - 版本边界：tf_crop_and_resize 自 Resize-11 引入，v11 可用，v10 明确报错；
//   - roi 缺失/长度不符/空 roi 显式报错，不静默回退。
func TestResizeTFCropAndResize(t *testing.T) {
	x4 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
	}
	axes := ir.AttrInts{Value: []int64{2, 3}}
	tfAttrs := func(extra map[string]ir.AttrValue) map[string]ir.AttrValue {
		attrs := map[string]ir.AttrValue{
			"mode":                           opset18String("linear"),
			"coordinate_transformation_mode": opset18String("tf_crop_and_resize"),
		}
		for k, v := range extra {
			attrs[k] = v
		}
		return attrs
	}

	t.Run("linear_axes_roi", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{"axes": axes}), 1)
		out, err := resizeRunROI(t, node, x4(), []int64{2, 2}, []float32{0.25, 0.25, 0.75, 0.75})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("shape = %v", out.Shape())
		}
		assertClose(t, "Resize tf_crop linear", out.Data(), []float32{4.75, 6.25, 10.75, 12.25}, 1e-5)
	})

	t.Run("cubic_axes_roi", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{"axes": axes, "mode": opset18String("cubic")}), 1)
		out, err := resizeRunROI(t, node, x4(), []int64{2, 2}, []float32{0.25, 0.25, 0.75, 0.75})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		assertClose(t, "Resize tf_crop cubic", out.Data(), []float32{4.339844, 6.003906, 10.996094, 12.660156}, 1e-5)
	})

	t.Run("nearest_axes_roi", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{
			"axes":         axes,
			"mode":         opset18String("nearest"),
			"nearest_mode": opset18String("floor"),
		}), 1)
		out, err := resizeRunROI(t, node, x4(), []int64{2, 2}, []float32{0.25, 0.25, 0.75, 0.75})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		assertClose(t, "Resize tf_crop nearest", out.Data(), []float32{1, 3, 9, 11}, 1e-6)
	})

	t.Run("keep_aspect_not_larger", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("not_larger"),
		}), 1)
		out, err := resizeRunROI(t, node, x4(), []int64{3, 3}, []float32{0.25, 0.25, 0.75, 0.75})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 3, 3}) {
			t.Fatalf("shape = %v, want [1 1 3 3]", out.Shape())
		}
		want := []float32{4.75, 5.5, 6.25, 7.75, 8.5, 9.25, 10.75, 11.5, 12.25}
		assertClose(t, "Resize tf_crop keep not_larger", out.Data(), want, 1e-5)
	})

	t.Run("no_axes_full_roi_and_v11", func(t *testing.T) {
		want := []float32{4.75, 6.25, 10.75, 12.25}
		roi := []float32{0, 0, 0.25, 0.25, 1, 1, 0.75, 0.75}
		for _, version := range []int64{11, 18} {
			node := opset18Node("Resize", version, map[string]ir.AttrValue{
				"mode":                           opset18String("linear"),
				"coordinate_transformation_mode": opset18String("tf_crop_and_resize"),
			}, 1)
			// v11 的输入布局仍为 (X, roi, scales, sizes)；空 scales 由 nil 表示。
			out, err := resizeRunROI(t, node, x4(), []int64{1, 1, 2, 2}, roi)
			if err != nil {
				t.Fatalf("v%d opResize: %v", version, err)
			}
			if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
				t.Fatalf("v%d shape = %v", version, out.Shape())
			}
			assertClose(t, "Resize tf_crop full roi", out.Data(), want, 1e-5)
		}
	})

	t.Run("extrapolation_value", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{
			"axes":                axes,
			"extrapolation_value": ir.AttrFloat{Value: 7.5},
		}), 1)
		out, err := resizeRunROI(t, node, x4(), []int64{4, 2}, []float32{-0.25, 0.25, 1.25, 0.75})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 4, 2}) {
			t.Fatalf("shape = %v, want [1 1 4 2]", out.Shape())
		}
		// 越界输出坐标（H=0 与 H=3）取 extrapolation_value；其余按 roi 坐标插值。
		// 该期望与 ONNX ReferenceEvaluator 一致（ORT 在此组合下未应用 extrapolation）。
		want := []float32{7.5, 7.5, 4.75, 6.25, 10.75, 12.25, 7.5, 7.5}
		assertClose(t, "Resize tf_crop extrapolation", out.Data(), want, 1e-5)
	})

	t.Run("version_gate_v10_rejected", func(t *testing.T) {
		node := opset18Node("Resize", 10, map[string]ir.AttrValue{
			"mode":                           opset18String("linear"),
			"coordinate_transformation_mode": opset18String("tf_crop_and_resize"),
		}, 1)
		if _, err := resizeRun(t, node, opset18FloatTensor(tensor.Shape{2, 2}, 1, 2, 4, 5), []float32{2, 2}, nil); err == nil {
			t.Fatal("v10 tf_crop_and_resize: expected error")
		}
	})

	t.Run("invalid_or_missing_roi", func(t *testing.T) {
		node := opset18Node("Resize", 18, tfAttrs(map[string]ir.AttrValue{"axes": axes}), 1)
		x := x4()
		sizes := tensor.NewDense[int64](tensor.Shape{2}, []int64{2, 2})
		// 缺失 roi（tf_crop 需要非空 roi）。
		if _, err := opResize(node, []tensor.Tensor{x, nil, nil, sizes}); err == nil {
			t.Fatal("missing roi: expected error")
		}
		// 空 roi。
		emptyRoi := tensor.NewDense[float32](tensor.Shape{0}, nil)
		if _, err := opResize(node, []tensor.Tensor{x, emptyRoi, nil, sizes}); err == nil {
			t.Fatal("empty roi: expected error")
		}
		// roi 长度应为 2*len(axes)=4。
		shortRoi := tensor.NewDense[float32](tensor.Shape{2}, []float32{0, 1})
		if _, err := opResize(node, []tensor.Tensor{x, shortRoi, nil, sizes}); err == nil {
			t.Fatal("short roi: expected error")
		}
	})
}

// TestResizeHalfPixelSymmetricOpset19 验证 Resize-19 的 half_pixel_symmetric 坐标模式：
//   - stretch sizes 时 adjustment=1，与 half_pixel 相同；
//   - keep_aspect_ratio_policy / scales 导致 outSize != scale*inSize 时按 ONNX-19 公式
//     使用 adjustment=outSize/(scale*inSize)，与 ORT/Reference 数值一致；
//   - 版本边界：Resize-18 及更早版本使用该模式明确报错（v19 才引入）。
func TestResizeHalfPixelSymmetricOpset19(t *testing.T) {
	x4 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 4, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
	}
	x34 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 3, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
	}
	x55 := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{1, 1, 5, 5}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25)
	}
	axes := ir.AttrInts{Value: []int64{2, 3}}
	attrs := func(extra map[string]ir.AttrValue) map[string]ir.AttrValue {
		m := map[string]ir.AttrValue{
			"mode":                           opset18String("linear"),
			"coordinate_transformation_mode": opset18String("half_pixel_symmetric"),
		}
		for k, v := range extra {
			m[k] = v
		}
		return m
	}

	t.Run("stretch_sizes_equals_half_pixel", func(t *testing.T) {
		node := opset18Node("Resize", 19, attrs(map[string]ir.AttrValue{"axes": axes}), 1)
		out, err := resizeRun(t, node, x4(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("shape = %v", out.Shape())
		}
		assertClose(t, "Resize half_pixel_symmetric stretch", out.Data(), []float32{3.5, 5.5, 11.5, 13.5}, 1e-5)
	})

	t.Run("keep_aspect_not_larger", func(t *testing.T) {
		node := opset18Node("Resize", 19, attrs(map[string]ir.AttrValue{
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("not_larger"),
		}), 1)
		out, err := resizeRun(t, node, x34(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		// 输入 3x4，scale=min(2/3,2/4)=0.5，out=2x2；H 轴 adjustment=2/(0.5*3)=4/3，
		// 与 half_pixel（结果为 3.5,5.5,9.5,11.5）不同。
		if !out.Shape().Equal(tensor.Shape{1, 1, 2, 2}) {
			t.Fatalf("shape = %v", out.Shape())
		}
		assertClose(t, "Resize half_pixel_symmetric keep not_larger", out.Data(), []float32{1.5, 3.5, 9.5, 11.5}, 1e-5)
	})

	t.Run("scales_fractional_output_truncation", func(t *testing.T) {
		node := opset18Node("Resize", 19, attrs(map[string]ir.AttrValue{"axes": axes}), 1)
		out, err := resizeRun(t, node, x55(), []float32{0.75, 0.75}, nil)
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		if !out.Shape().Equal(tensor.Shape{1, 1, 3, 3}) {
			t.Fatalf("shape = %v, want [1 1 3 3]", out.Shape())
		}
		want := []float32{5, 6.333333, 7.666667, 11.666667, 13, 14.333333, 18.333333, 19.666667, 21}
		assertClose(t, "Resize half_pixel_symmetric scales", out.Data(), want, 1e-5)
	})

	t.Run("nearest_keep_aspect", func(t *testing.T) {
		node := opset18Node("Resize", 19, attrs(map[string]ir.AttrValue{
			"axes":                     axes,
			"keep_aspect_ratio_policy": opset18String("not_larger"),
			"mode":                     opset18String("nearest"),
			"nearest_mode":             opset18String("floor"),
		}), 1)
		out, err := resizeRun(t, node, x34(), nil, []int64{2, 2})
		if err != nil {
			t.Fatalf("opResize: %v", err)
		}
		assertClose(t, "Resize half_pixel_symmetric nearest", out.Data(), []float32{1, 3, 9, 11}, 1e-6)
	})

	t.Run("version_boundary_v18_rejected", func(t *testing.T) {
		node := opset18Node("Resize", 18, attrs(map[string]ir.AttrValue{"axes": axes}), 1)
		if _, err := resizeRun(t, node, x4(), nil, []int64{2, 2}); err == nil {
			t.Fatal("v18 half_pixel_symmetric: expected error")
		}
	})
}
