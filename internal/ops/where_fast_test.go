package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// refWhere 是 Where 的通用逐元素参考实现（使用 tensor.BroadcastIndex，与快速路径独立）。
func refWhere[T tensor.Numeric](cond *tensor.Dense[uint8], x, y *tensor.Dense[T]) (tensor.Shape, []T) {
	outShape, _ := tensor.BroadcastShape(cond.Shape(), x.Shape())
	outShape, _ = tensor.BroadcastShape(outShape, y.Shape())
	out := make([]T, outShape.Size())
	outStrides := tensor.Strides(outShape)
	cS := tensor.Strides(cond.Shape())
	xS := tensor.Strides(x.Shape())
	yS := tensor.Strides(y.Shape())
	cd, xd, yd := cond.Data(), x.Data(), y.Data()
	for i := range out {
		ci := tensor.BroadcastIndex(i, outShape, cond.Shape(), outStrides, cS)
		xi := tensor.BroadcastIndex(i, outShape, x.Shape(), outStrides, xS)
		yi := tensor.BroadcastIndex(i, outShape, y.Shape(), outStrides, yS)
		if cd[ci] != 0 {
			out[i] = xd[xi]
		} else {
			out[i] = yd[yi]
		}
	}
	return outShape, out
}

// checkWhereFast 比较 opWhere 与通用参考实现（形状 + 逐元素）。
func checkWhereFast[T tensor.Numeric](t *testing.T, name string, cond *tensor.Dense[uint8], x, y *tensor.Dense[T]) {
	t.Helper()
	wantShape, want := refWhere(cond, x, y)
	gotT, err := opWhere(nil, []tensor.Tensor{cond, x, y})
	if err != nil {
		t.Fatalf("%s: opWhere: %v", name, err)
	}
	got := gotT[0].(*tensor.Dense[T])
	if !got.Shape().Equal(wantShape) {
		t.Fatalf("%s: shape = %v, want %v", name, got.Shape(), wantShape)
	}
	gd := got.Data()
	for i := range want {
		if gd[i] != want[i] {
			t.Fatalf("%s: out[%d] = %v, want %v (shape %v)", name, i, gd[i], want[i], wantShape)
		}
	}
}

func f32Dense(n int, seed uint32) []float32 {
	u := lcgU8(n, seed)
	out := make([]float32, n)
	for i := range u {
		out[i] = float32(u[i])/255.0*2 - 1
	}
	return out
}

func i32Dense(n int, seed uint32) []int32 {
	u := lcgU8(n, seed)
	out := make([]int32, n)
	for i := range u {
		out[i] = int32(u[i]) - 128
	}
	return out
}

func condDense(shape tensor.Shape, seed uint32, threshold uint8) *tensor.Dense[uint8] {
	u := lcgU8(shape.Size(), seed)
	for i := range u {
		if u[i] >= threshold {
			u[i] = 1
		} else {
			u[i] = 0
		}
	}
	return tensor.NewDense[uint8](shape, u)
}

// TestWhereBroadcastFastPaths 覆盖标量 x / 标量 y + cond 广播（SenseVoice 注意力 mask 形态）、
// cond 同形、cond 标量、以及各种回退/混合广播形状；结果必须与通用广播完全一致。
func TestWhereBroadcastFastPaths(t *testing.T) {
	// x 标量（shape [] 与 [1,1] 都测）× y 输出同形；cond 各种广播。
	for _, c := range []struct {
		name      string
		condShape tensor.Shape
		xShape    tensor.Shape
		yShape    tensor.Shape
	}{
		{"scalar x, cond [B,1,1,T]", tensor.Shape{2, 1, 1, 4}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"x [1,1], cond [B,1,1,T]", tensor.Shape{2, 1, 1, 4}, tensor.Shape{1, 1}, tensor.Shape{2, 3, 5, 4}},
		{"scalar x, cond [1,1,1,T]", tensor.Shape{1, 1, 1, 4}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"scalar x, cond [B,1,1,1]", tensor.Shape{2, 1, 1, 1}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"scalar x, cond same out", tensor.Shape{2, 3, 5, 4}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"scalar x, cond scalar [1]", tensor.Shape{1}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"scalar x, cond [1,1,1,1]", tensor.Shape{1, 1, 1, 1}, tensor.Shape{}, tensor.Shape{2, 3, 5, 4}},
		{"x [2,3,5,4], scalar y, cond [B,1,1,T]", tensor.Shape{2, 1, 1, 4}, tensor.Shape{2, 3, 5, 4}, tensor.Shape{}},
		{"x [2,3,5,4], scalar y [1], cond same out", tensor.Shape{2, 3, 5, 4}, tensor.Shape{2, 3, 5, 4}, tensor.Shape{1}},
		{"x [2,3,5,4], scalar y, cond scalar", tensor.Shape{1, 1, 1, 1}, tensor.Shape{2, 3, 5, 4}, tensor.Shape{}},
		// 回退到通用广播（x/y 均非标量或均标量）：
		{"scalar x and scalar y, cond [B,1,1,T]", tensor.Shape{2, 1, 1, 4}, tensor.Shape{}, tensor.Shape{}},
		{"x/y out, cond broadcast", tensor.Shape{2, 1, 1, 4}, tensor.Shape{2, 3, 5, 4}, tensor.Shape{2, 3, 5, 4}},
		{"x out, y [1,3,1,4]", tensor.Shape{2, 1, 1, 4}, tensor.Shape{2, 3, 5, 4}, tensor.Shape{1, 3, 1, 4}},
		{"scalar output", tensor.Shape{}, tensor.Shape{}, tensor.Shape{}},
	} {
		t.Run("f32/"+c.name, func(t *testing.T) {
			cond := condDense(c.condShape, 0x51, 128)
			x := tensor.NewDense[float32](c.xShape, f32Dense(c.xShape.Size(), 0x61))
			y := tensor.NewDense[float32](c.yShape, f32Dense(c.yShape.Size(), 0x71))
			checkWhereFast(t, c.name, cond, x, y)
		})
		t.Run("i32/"+c.name, func(t *testing.T) {
			cond := condDense(c.condShape, 0x52, 100)
			x := tensor.NewDense[int32](c.xShape, i32Dense(c.xShape.Size(), 0x62))
			y := tensor.NewDense[int32](c.yShape, i32Dense(c.yShape.Size(), 0x72))
			checkWhereFast(t, c.name, cond, x, y)
		})
	}

	// 全 0 / 全 1 cond 的快速路径边界。
	t.Run("cond all false / all true", func(t *testing.T) {
		y := tensor.NewDense[float32](tensor.Shape{2, 3, 5, 4}, f32Dense(2*3*5*4, 0x81))
		x := tensor.NewDense[float32](tensor.Shape{}, []float32{-99.5})
		for _, v := range []uint8{0, 1} {
			cond := tensor.NewDense[uint8](tensor.Shape{2, 1, 1, 4}, make([]uint8, 8))
			for i := range cond.Data() {
				cond.Data()[i] = v
			}
			checkWhereFast(t, "cond constant", cond, x, y)
			if v == 0 {
				gotT, err := opWhere(nil, []tensor.Tensor{cond, x, y})
				if err != nil {
					t.Fatal(err)
				}
				gd := gotT[0].(*tensor.Dense[float32]).Data()
				yd := y.Data()
				for i := range gd {
					if gd[i] != yd[i] {
						t.Fatalf("all-false: out[%d]=%v, want y=%v", i, gd[i], yd[i])
					}
				}
			} else {
				gotT, err := opWhere(nil, []tensor.Tensor{cond, x, y})
				if err != nil {
					t.Fatal(err)
				}
				for i, gv := range gotT[0].(*tensor.Dense[float32]).Data() {
					if gv != -99.5 {
						t.Fatalf("all-true: out[%d]=%v, want -99.5", i, gv)
					}
				}
			}
		}
	})
}
