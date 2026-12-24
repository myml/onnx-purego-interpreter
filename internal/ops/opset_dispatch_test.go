package ops

import (
	"math"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// softmaxRef 对一组数做数值稳定的 softmax，供版本分派测试计算期望值。
func softmaxRef(x []float32) []float32 {
	maxV := x[0]
	for _, v := range x[1:] {
		if v > maxV {
			maxV = v
		}
	}
	out := make([]float32, len(x))
	var sum float64
	for i, v := range x {
		e := math.Exp(float64(v - maxV))
		out[i] = float32(e)
		sum += e
	}
	for i := range out {
		out[i] = float32(float64(out[i]) / sum)
	}
	return out
}

// TestSoftmaxOpsetBoundary 验证 Softmax 在 opset 11 与 13 的默认轴/语义分派：
// v11 默认 axis=1 且为 flatten 语义（按 outer×inner 展平后归一化），
// v13 默认 axis=-1 只在最后一轴归一化。两者对同一 3D 输入结果不同。
func TestSoftmaxOpsetBoundary(t *testing.T) {
	x := tensor.NewDense[float32](tensor.Shape{2, 2, 2}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	run := func(opset int64) []float32 {
		node := &ir.Node{OpType: "Softmax", OpsetVersion: opset, Attrs: map[string]ir.AttrValue{}}
		out, err := opSoftmax(node, []tensor.Tensor{x})
		if err != nil {
			t.Fatalf("opSoftmax(opset=%d): %v", opset, err)
		}
		return out[0].(*tensor.Dense[float32]).Data()
	}

	want11 := append(softmaxRef([]float32{1, 2, 3, 4}), softmaxRef([]float32{5, 6, 7, 8})...)
	want13 := append(append(append(softmaxRef([]float32{1, 2}), softmaxRef([]float32{3, 4})...), softmaxRef([]float32{5, 6})...), softmaxRef([]float32{7, 8})...)

	assertClose(t, "Softmax v11 default axis(flatten)", run(11), want11, 1e-6)
	assertClose(t, "Softmax v13 default axis(-1)", run(13), want13, 1e-6)

	got11, got13 := run(11), run(13)
	diff := false
	for i := range got11 {
		if math.Abs(float64(got11[i]-got13[i])) > 1e-4 {
			diff = true
			break
		}
	}
	if !diff {
		t.Fatal("Softmax v11 and v13 should differ on this input")
	}
}

// TestReduceAxesOpsetBoundary 验证 ReduceMax 在 opset 18 从输入取 axes、
// 在 opset 17 从属性取 axes 的分派边界。
func TestReduceAxesOpsetBoundary(t *testing.T) {
	x := tensor.NewDense[float32](tensor.Shape{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	keep0 := ir.AttrInt{Value: 0}

	// opset 18：axes 为第 2 个输入（axis=1）。
	node18 := &ir.Node{OpType: "ReduceMax", OpsetVersion: 18, Attrs: map[string]ir.AttrValue{"keepdims": keep0}}
	axes := tensor.NewDense[int64](tensor.Shape{1}, []int64{1})
	out18, err := opReduceMax(node18, []tensor.Tensor{x, axes})
	if err != nil {
		t.Fatalf("opReduceMax(opset=18): %v", err)
	}
	assertClose(t, "ReduceMax v18 axes input", out18[0].(*tensor.Dense[float32]).Data(), []float32{3, 6}, 1e-6)

	// opset 17：axes 为属性（axis=0）。
	node17 := &ir.Node{OpType: "ReduceMax", OpsetVersion: 17, Attrs: map[string]ir.AttrValue{
		"axes":     ir.AttrInts{Value: []int64{0}},
		"keepdims": keep0,
	}}
	out17, err := opReduceMax(node17, []tensor.Tensor{x})
	if err != nil {
		t.Fatalf("opReduceMax(opset=17): %v", err)
	}
	assertClose(t, "ReduceMax v17 axes attr", out17[0].(*tensor.Dense[float32]).Data(), []float32{4, 5, 6}, 1e-6)
}

// TestResizeDefaultCoordModeBoundary 验证 Resize 默认 coordinate_transformation_mode：
// opset 10 默认 asymmetric，opset 11+ 默认 half_pixel（二者对 linear 上采样结果不同）。
func TestResizeDefaultCoordModeBoundary(t *testing.T) {
	x := tensor.NewDense[float32](tensor.Shape{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	scales := tensor.NewDense[float32](tensor.Shape{4}, []float32{1, 1, 2, 2})
	run := func(opset int64, coordMode string) []float32 {
		attrs := map[string]ir.AttrValue{"mode": ir.AttrString{Value: "linear"}}
		if coordMode != "" {
			attrs["coordinate_transformation_mode"] = ir.AttrString{Value: coordMode}
		}
		node := &ir.Node{OpType: "Resize", OpsetVersion: opset, Attrs: attrs}
		out, err := opResize(node, []tensor.Tensor{x, nil, scales, nil})
		if err != nil {
			t.Fatalf("opResize(opset=%d, coord=%q): %v", opset, coordMode, err)
		}
		return out[0].(*tensor.Dense[float32]).Data()
	}

	default10 := run(10, "")
	explicit10 := run(10, "asymmetric")
	default11 := run(11, "")
	explicit11 := run(11, "half_pixel")

	assertClose(t, "Resize v10 default == asymmetric", default10, explicit10, 1e-6)
	assertClose(t, "Resize v11 default == half_pixel", default11, explicit11, 1e-6)

	diff := false
	for i := range default10 {
		if math.Abs(float64(default10[i]-default11[i])) > 1e-4 {
			diff = true
			break
		}
	}
	if !diff {
		t.Fatal("Resize v10 (asymmetric) and v11 (half_pixel) should differ on linear upscale")
	}
}
