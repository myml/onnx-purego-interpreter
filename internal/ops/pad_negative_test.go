package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestPadNegativePads 验证 ONNX Pad 的负 pads（裁剪）与“裁剪+正 padding”语义。
// 之前的实现直接按 pads 计算输出下标，负值会导致切片下溢（MeloTTS 极短文本
// 的序列长度处理曾因此 panic）。
func TestPadNegativePads(t *testing.T) {
	cases := []struct {
		name  string
		shape tensor.Shape
		in    []float32
		pads  []int64
		mode  string
		want  []float32
	}{
		{
			name:  "1d_crop_tail_and_pad_head",
			shape: tensor.Shape{5},
			in:    []float32{1, 2, 3, 4, 5},
			pads:  []int64{1, -2},
			mode:  "constant",
			want:  []float32{0, 1, 2, 3},
		},
		{
			name:  "1d_crop_head_and_pad_tail",
			shape: tensor.Shape{5},
			in:    []float32{1, 2, 3, 4, 5},
			pads:  []int64{-1, 1},
			mode:  "constant",
			want:  []float32{2, 3, 4, 5, 0},
		},
		{
			name:  "1d_crop_both_sides",
			shape: tensor.Shape{5},
			in:    []float32{1, 2, 3, 4, 5},
			pads:  []int64{-1, -1},
			mode:  "constant",
			want:  []float32{2, 3, 4},
		},
		{
			name:  "2d_crop_then_pad_cols",
			shape: tensor.Shape{2, 3},
			in:    []float32{1, 2, 3, 4, 5, 6},
			pads:  []int64{0, -1, 0, 1}, // begin=(0,-1), end=(0,1)
			mode:  "constant",
			want:  []float32{2, 3, 0, 5, 6, 0},
		},
		{
			name:  "2d_crop_rows_and_cols",
			shape: tensor.Shape{3, 3},
			in:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9},
			pads:  []int64{-1, -1, 0, 0}, // begin=(-1,-1), end=(0,0)
			mode:  "constant",
			want:  []float32{5, 6, 8, 9},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := tensor.NewDense[float32](tc.shape, append([]float32(nil), tc.in...))
			out := padDenseWithMode(x, tc.pads, float32(0), tc.mode)
			if got := out.Data(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("data = %v, want %v (shape=%v)", got, tc.want, out.Shape())
			}
			// 输出元素数必须等于输出形状的大小。
			if out.Len() != len(tc.want) {
				t.Fatalf("len = %d, want %d", out.Len(), len(tc.want))
			}
		})
	}
}
