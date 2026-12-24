package ops

import (
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件（无 build tag）验证 Add/Sub/Mul/Div 的 float32 SIMD 快速路径：
// 同形状/左标量/右标量、尾块、UseSIMD 开关与标量回退逐位一致。
// 默认构建（无 SIMD）下 on/off 都走通用标量路径，测试同样通过。

func binarySIMDTestInput(n int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		v := rng.Float32()*8 - 4
		if v == 0 {
			v = 0.25
		}
		out[i] = v
	}
	return out
}

func TestBinarySIMDFastPath(t *testing.T) {
	old := activeActConfig
	defer func() { activeActConfig = old }()
	on := DefaultKernelConfig()
	off := DefaultKernelConfig()
	off.UseSIMD = false

	ops := []struct {
		name string
		fn   func([]tensor.Tensor) ([]tensor.Tensor, error)
		calc func(a, b float32) float32
	}{
		{"Add", func(in []tensor.Tensor) ([]tensor.Tensor, error) {
			return opAdd(makeNode("Add", nil), in)
		}, func(a, b float32) float32 { return a + b }},
		{"Sub", func(in []tensor.Tensor) ([]tensor.Tensor, error) {
			return opSub(makeNode("Sub", nil), in)
		}, func(a, b float32) float32 { return a - b }},
		{"Mul", func(in []tensor.Tensor) ([]tensor.Tensor, error) {
			return opMul(makeNode("Mul", nil), in)
		}, func(a, b float32) float32 { return a * b }},
		{"Div", func(in []tensor.Tensor) ([]tensor.Tensor, error) {
			return opDiv(makeNode("Div", nil), in)
		}, func(a, b float32) float32 { return a / b }},
	}

	for n := range map[int]bool{1: true, 7: true, 8: true, 9: true, 31: true, 100: true} {
		ad := binarySIMDTestInput(n, int64(31000+n))
		bd := binarySIMDTestInput(n, int64(32000+n))
		for _, op := range ops {
			want := make([]float32, n)
			for i := range want {
				want[i] = op.calc(ad[i], bd[i])
			}
			var gotOn, gotOff []float32
			for _, tc := range []struct {
				name string
				kc   *KernelConfig
				dst  *[]float32
			}{{"default", on, &gotOn}, {"UseSIMD=false", off, &gotOff}} {
				activeActConfig = tc.kc
				out, err := op.fn([]tensor.Tensor{
					tensor.NewDense[float32](tensor.Shape{n}, append([]float32(nil), ad...)),
					tensor.NewDense[float32](tensor.Shape{n}, append([]float32(nil), bd...)),
				})
				if err != nil {
					t.Fatalf("%s/n=%d/%s: %v", op.name, n, tc.name, err)
				}
				d := out[0].(*tensor.Dense[float32])
				if !d.Shape().Equal(tensor.Shape{n}) {
					t.Fatalf("%s/n=%d/%s: shape %v", op.name, n, tc.name, d.Shape())
				}
				activationSIMDTestCheck(t, op.name+"/"+tc.name, d.Data(), want, true)
				*tc.dst = append([]float32(nil), d.Data()...)
			}
			activationSIMDTestCheck(t, op.name+"/default-vs-off", gotOn, gotOff, true)
		}
	}

	// 标量广播：右标量、左标量，以及非 8 倍数长度尾块；验证形状与运算顺序。
	const n = 37
	src := binarySIMDTestInput(n, 33000)
	scalar := float32(-1.75)
	for _, op := range ops {
		var gotOn, gotOff []float32
		for _, tc := range []struct {
			name string
			kc   *KernelConfig
			dst  *[]float32
		}{{"default", on, &gotOn}, {"UseSIMD=false", off, &gotOff}} {
			activeActConfig = tc.kc
			for _, left := range []bool{false, true} {
				var in []tensor.Tensor
				if left {
					in = []tensor.Tensor{
						tensor.NewDense[float32](tensor.Shape{}, []float32{scalar}),
						tensor.NewDense[float32](tensor.Shape{n}, append([]float32(nil), src...)),
					}
				} else {
					in = []tensor.Tensor{
						tensor.NewDense[float32](tensor.Shape{n}, append([]float32(nil), src...)),
						tensor.NewDense[float32](tensor.Shape{n}, append([]float32(nil), src...)),
					}
					in[1] = tensor.NewDense[float32](tensor.Shape{}, []float32{scalar})
				}
				out, err := op.fn(in)
				if err != nil {
					t.Fatalf("%s/n=%d/%s/left=%v: %v", op.name, n, tc.name, left, err)
				}
				d := out[0].(*tensor.Dense[float32])
				if !d.Shape().Equal(tensor.Shape{n}) {
					t.Fatalf("%s/n=%d/%s/left=%v: shape %v", op.name, n, tc.name, left, d.Shape())
				}
				want := make([]float32, n)
				for i := range want {
					if left {
						want[i] = op.calc(scalar, src[i])
					} else {
						want[i] = op.calc(src[i], scalar)
					}
				}
				activationSIMDTestCheck(t, op.name+"/scalar", d.Data(), want, true)
				*tc.dst = append([]float32(nil), d.Data()...)
			}
		}
		activationSIMDTestCheck(t, op.name+"/scalar-default-vs-off", gotOn, gotOff, true)
	}
}
