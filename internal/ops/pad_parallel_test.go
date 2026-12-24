package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

func TestPadParallelMatchesSerial(t *testing.T) {
	oldMin, oldCfg := padParallelMin, activeActConfig
	defer func() {
		padParallelMin, activeActConfig = oldMin, oldCfg
	}()
	activeActConfig = DefaultKernelConfig()

	cases := []struct {
		name string
		sh   tensor.Shape
		pads []int64
		mode string
		val  float32
	}{
		{"1d_const0", tensor.Shape{5000}, []int64{3, 2}, "constant", 0},
		{"1d_const7", tensor.Shape{5000}, []int64{-2, 3}, "constant", 7.5},
		{"2d_const", tensor.Shape{40, 120}, []int64{2, 3, 1, 4}, "constant", -1.25},
		{"2d_reflect", tensor.Shape{40, 120}, []int64{3, 2, 4, 1}, "reflect", 0},
		{"2d_edge", tensor.Shape{40, 120}, []int64{2, 5, 3, 2}, "edge", 0},
		{"3d_const", tensor.Shape{2, 8, 300}, []int64{1, 2, 3, 2, 1, 4}, "constant", 0.5},
		{"3d_reflect", tensor.Shape{2, 8, 300}, []int64{0, 2, 3, 0, 1, 2}, "reflect", 0},
		{"4d_pad", tensor.Shape{1, 4, 16, 70}, []int64{0, 1, 2, 3, 0, 1, 1, 2}, "constant", 0},
	}
	for _, tc := range cases {
		n := tc.sh.Size()
		data := make([]float32, n)
		for i := range data {
			data[i] = float32((i%97)-48) * 0.125
		}
		mk := func() []float32 {
			return padDenseWithMode(tensor.NewDense[float32](tc.sh, append([]float32(nil), data...)), tc.pads, tc.val, tc.mode).Data()
		}
		padParallelMin = 1 << 30
		want := mk()
		padParallelMin = 1
		got := mk()
		if len(got) != len(want) {
			t.Fatalf("%s: len %d != %d", tc.name, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: mismatch at %d: %v != %v", tc.name, i, got[i], want[i])
			}
		}
		// UseParallelOps=false 必须回退串行且结果逐位一致。
		activeActConfig = &KernelConfig{UseParallelOps: false}
		padParallelMin = 1
		got2 := mk()
		activeActConfig = DefaultKernelConfig()
		for i := range want {
			if got2[i] != want[i] {
				t.Fatalf("%s: serial fallback mismatch at %d: %v != %v", tc.name, i, got2[i], want[i])
			}
		}
	}
}
