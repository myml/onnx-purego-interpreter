package ops

import (
	"math"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestLayerNormF64 验证 LayerNormalization 的 float64 输入：
//   - 单输出 Y 为 float64；
//   - 多输出 Mean/InvStdDev 默认 stash_type=1 时为 float32（ONNX U 类型仅允许 float/bf16），
//     形状与 X 同秩且 axis 及之后维度置 1；
//   - axis 归一化、scale/bias 校验与 f32 路径一致；
//   - stash_type!=1 的多输出仍明确报错；
//   - 版本边界：LayerNorm 自 opset 17 引入，f64 在 v17/v18 均可用。
func TestLayerNormF64(t *testing.T) {
	x := tensor.NewDense[float64](tensor.Shape{2, 2}, []float64{1, 2, 3, 4})
	scaleRow := tensor.NewDense[float64](tensor.Shape{2}, []float64{1, 1})
	biasRow := tensor.NewDense[float64](tensor.Shape{2}, []float64{0, 0})
	scaleAxis0 := tensor.NewDense[float64](tensor.Shape{4}, []float64{1, 1, 1, 1})
	biasAxis0 := tensor.NewDense[float64](tensor.Shape{4}, []float64{0, 0, 0, 0})
	lnNode := func(version int64, nOut int, axis int64, stashType int64) *ir.Node {
		attrs := map[string]ir.AttrValue{"axis": opset18Int(axis)}
		if stashType != 0 {
			attrs["stash_type"] = opset18Int(stashType)
		}
		return opset18Node("LayerNormalization", version, attrs, nOut)
	}
	invRow := 1.0 / math.Sqrt(0.25+1e-5)

	t.Run("single_output_axis_neg1", func(t *testing.T) {
		want := []float64{-0.5 * invRow, 0.5 * invRow, -0.5 * invRow, 0.5 * invRow}
		for _, version := range []int64{17, 18} {
			out, err := opLayerNormalization(lnNode(version, 1, -1, 0), []tensor.Tensor{x, scaleRow, biasRow})
			if err != nil {
				t.Fatalf("v%d LayerNormalization: %v", version, err)
			}
			if len(out) != 1 {
				t.Fatalf("v%d output count = %d, want 1", version, len(out))
			}
			y, ok := out[0].(*tensor.Dense[float64])
			if !ok {
				t.Fatalf("v%d Y type = %T, want *tensor.Dense[float64]", version, out[0])
			}
			if !y.Shape().Equal(tensor.Shape{2, 2}) {
				t.Fatalf("v%d Y shape = %v", version, y.Shape())
			}
			for i, v := range y.Data() {
				if math.Abs(v-want[i]) > 1e-6 {
					t.Fatalf("v%d Y[%d] = %v, want %v", version, i, v, want[i])
				}
			}
		}
	})

	t.Run("multi_output_axis_neg1", func(t *testing.T) {
		out, err := opLayerNormalization(lnNode(17, 3, -1, 0), []tensor.Tensor{x, scaleRow, biasRow})
		if err != nil {
			t.Fatalf("LayerNormalization: %v", err)
		}
		if len(out) != 3 {
			t.Fatalf("output count = %d, want 3", len(out))
		}
		y, ok := out[0].(*tensor.Dense[float64])
		if !ok {
			t.Fatalf("Y type = %T, want *tensor.Dense[float64]", out[0])
		}
		for i, v := range y.Data() {
			want := []float64{-0.5 * invRow, 0.5 * invRow, -0.5 * invRow, 0.5 * invRow}[i]
			if math.Abs(v-want) > 1e-6 {
				t.Fatalf("Y[%d] = %v, want %v", i, v, want)
			}
		}
		mean, ok := out[1].(*tensor.Dense[float32])
		if !ok {
			t.Fatalf("Mean type = %T, want *tensor.Dense[float32]", out[1])
		}
		inv, ok := out[2].(*tensor.Dense[float32])
		if !ok {
			t.Fatalf("InvStdDev type = %T, want *tensor.Dense[float32]", out[2])
		}
		if !mean.Shape().Equal(tensor.Shape{2, 1}) || !inv.Shape().Equal(tensor.Shape{2, 1}) {
			t.Fatalf("stats shapes = %v, %v, want [2 1]", mean.Shape(), inv.Shape())
		}
		for i, want := range []float32{1.5, 3.5} {
			if math.Abs(float64(mean.Data()[i]-want)) > 1e-6 {
				t.Fatalf("Mean[%d] = %v, want %v", i, mean.Data()[i], want)
			}
		}
		for i := range inv.Data() {
			if math.Abs(float64(inv.Data()[i])-float64(float32(invRow))) > 1e-6 {
				t.Fatalf("InvStdDev[%d] = %v, want %v", i, inv.Data()[i], float32(invRow))
			}
		}
	})

	t.Run("axis_0", func(t *testing.T) {
		out, err := opLayerNormalization(lnNode(18, 3, 0, 0), []tensor.Tensor{x, scaleAxis0, biasAxis0})
		if err != nil {
			t.Fatalf("LayerNormalization: %v", err)
		}
		y := out[0].(*tensor.Dense[float64])
		inv0 := 1.0 / math.Sqrt(1.25+1e-5)
		want := []float64{-1.5 * inv0, -0.5 * inv0, 0.5 * inv0, 1.5 * inv0}
		for i, v := range y.Data() {
			if math.Abs(v-want[i]) > 1e-6 {
				t.Fatalf("Y[%d] = %v, want %v", i, v, want[i])
			}
		}
		mean := out[1].(*tensor.Dense[float32])
		inv := out[2].(*tensor.Dense[float32])
		if !mean.Shape().Equal(tensor.Shape{1, 1}) || !inv.Shape().Equal(tensor.Shape{1, 1}) {
			t.Fatalf("stats shapes = %v, %v, want [1 1]", mean.Shape(), inv.Shape())
		}
		if math.Abs(float64(mean.Data()[0])-2.5) > 1e-6 {
			t.Fatalf("Mean = %v, want 2.5", mean.Data()[0])
		}
		if math.Abs(float64(inv.Data()[0])-float64(float32(inv0))) > 1e-6 {
			t.Fatalf("InvStdDev = %v, want %v", inv.Data()[0], float32(inv0))
		}
	})

	t.Run("stash_type_non1_multi_output_rejected", func(t *testing.T) {
		for _, st := range []int64{16, 11} {
			if _, err := opLayerNormalization(lnNode(18, 3, -1, st), []tensor.Tensor{x, scaleRow, biasRow}); err == nil {
				t.Fatalf("stash_type=%d multi-output: expected error", st)
			}
		}
	})

	t.Run("stash_type_1_multi_output_ok", func(t *testing.T) {
		if _, err := opLayerNormalization(lnNode(18, 3, -1, 1), []tensor.Tensor{x, scaleRow, biasRow}); err != nil {
			t.Fatalf("stash_type=1 multi-output: %v", err)
		}
	})

	t.Run("scale_length_validation", func(t *testing.T) {
		badScale := tensor.NewDense[float64](tensor.Shape{3}, []float64{1, 1, 1})
		if _, err := opLayerNormalization(lnNode(18, 1, -1, 0), []tensor.Tensor{x, badScale, biasRow}); err == nil {
			t.Fatal("bad scale length: expected error")
		}
	})
}
