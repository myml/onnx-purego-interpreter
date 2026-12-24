package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestPadConstantValueTypes 验证 Pad 的 constant_value 输入支持非零值并保持类型/精度：
// int32/int64/uint8/int8/f32/f64；int64 大值不经过 float32 丢失精度；
// 旧版本 (opset<=10) 的 value 属性回退保持原行为；Pad-18 axes + constant_value 组合。
func TestPadConstantValueTypes(t *testing.T) {
	pads := func(v ...int64) *tensor.Dense[int64] {
		return tensor.NewDense[int64](tensor.Shape{len(v)}, v)
	}
	padNode := func(version int64, attrs map[string]ir.AttrValue) *ir.Node {
		if attrs == nil {
			attrs = map[string]ir.AttrValue{}
		}
		if _, ok := attrs["mode"]; !ok {
			attrs["mode"] = opset18String("constant")
		}
		return opset18Node("Pad", version, attrs, 1)
	}
	run := func(node *ir.Node, inputs ...tensor.Tensor) tensor.Tensor {
		out, err := opPad(node, inputs)
		if err != nil {
			t.Fatalf("opPad: %v", err)
		}
		return out[0]
	}
	// 2D [2,2] 右侧补 1 列 → [2,3]。
	padRight := pads(0, 0, 0, 1)

	t.Run("int32_nonzero", func(t *testing.T) {
		x := tensor.NewDense[int32](tensor.Shape{2, 2}, []int32{1, 2, 3, 4})
		c := tensor.NewDense[int32](tensor.Shape{1}, []int32{42})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[int32])
		if !out.Shape().Equal(tensor.Shape{2, 3}) {
			t.Fatalf("shape = %v", out.Shape())
		}
		want := []int32{1, 2, 42, 3, 4, 42}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("int64_large_exact", func(t *testing.T) {
		const big int64 = 9007199254740993 // 2^53+1：经过 float32/float64 都会丢精度
		x := tensor.NewDense[int64](tensor.Shape{2, 2}, []int64{1, 2, 3, 4})
		c := tensor.NewDense[int64](tensor.Shape{1}, []int64{big})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[int64])
		want := []int64{1, 2, big, 3, 4, big}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("uint8_nonzero", func(t *testing.T) {
		x := tensor.NewDense[uint8](tensor.Shape{2, 2}, []uint8{1, 2, 3, 4})
		c := tensor.NewDense[uint8](tensor.Shape{1}, []uint8{200})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[uint8])
		want := []uint8{1, 2, 200, 3, 4, 200}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("int8_negative", func(t *testing.T) {
		x := tensor.NewDense[int8](tensor.Shape{2, 2}, []int8{1, 2, 3, 4})
		c := tensor.NewDense[int8](tensor.Shape{1}, []int8{-5})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[int8])
		want := []int8{1, 2, -5, 3, 4, -5}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("float32_nonzero", func(t *testing.T) {
		x := tensor.NewDense[float32](tensor.Shape{2, 2}, []float32{1, 2, 3, 4})
		c := tensor.NewDense[float32](tensor.Shape{1}, []float32{1.5})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[float32])
		want := []float32{1, 2, 1.5, 3, 4, 1.5}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("float64_precision", func(t *testing.T) {
		const cv float64 = 1.234567890123
		x := tensor.NewDense[float64](tensor.Shape{2, 2}, []float64{1, 2, 3, 4})
		c := tensor.NewDense[float64](tensor.Shape{1}, []float64{cv})
		out := run(padNode(18, nil), x, padRight, c).(*tensor.Dense[float64])
		want := []float64{1, 2, cv, 3, 4, cv}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("opset10_value_attribute_fallback", func(t *testing.T) {
		x := tensor.NewDense[int32](tensor.Shape{2, 2}, []int32{1, 2, 3, 4})
		node := padNode(10, map[string]ir.AttrValue{
			"mode":  opset18String("constant"),
			"pads":  ir.AttrInts{Value: []int64{0, 0, 0, 1}},
			"value": ir.AttrFloat{Value: 3},
		})
		out := run(node, x).(*tensor.Dense[int32])
		want := []int32{1, 2, 3, 3, 4, 3}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})

	t.Run("axes_with_constant_value", func(t *testing.T) {
		x := tensor.NewDense[int32](tensor.Shape{2, 3}, []int32{1, 2, 3, 4, 5, 6})
		p := pads(0, 2) // axes=[1]：dim1 begin=0, end=2
		c := tensor.NewDense[int32](tensor.Shape{1}, []int32{7})
		axes := pads(1)
		out := run(padNode(18, nil), x, p, c, axes).(*tensor.Dense[int32])
		if !out.Shape().Equal(tensor.Shape{2, 5}) {
			t.Fatalf("shape = %v, want [2 5]", out.Shape())
		}
		want := []int32{1, 2, 3, 7, 7, 4, 5, 6, 7, 7}
		if got := out.Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("data = %v, want %v", got, want)
		}
	})
}
