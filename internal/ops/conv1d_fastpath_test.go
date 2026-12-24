package ops

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件覆盖 1-D 卷积的 float32 快速路径（im2col + convGemmF32 系列）与
// 非 float32 标量回退。参考实现使用 float64 累加，独立于 conv1d 的快速路径。

type conv1dTestCase struct {
	name              string
	N, C, L           int
	OC, K, group      int
	stride, dilation  int
	padLeft, padRight int
	bias              bool
}

func conv1dTestRandom(rng *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = rng.Float32()*2 - 1
	}
	return s
}

// conv1dTestRef 是 ONNX Conv 1-D 的 float64 累加参考实现。
// 语义与 conv1d 标量路径一致（bias 作为初值，窗口越界按 0 处理）。
func conv1dTestRef(
	xData, wData, biasData []float32,
	N, C, L, OC, K, group, icPerGroup, ocPerGroup,
	stride, dilation, padLeft, outL int,
) []float32 {
	out := make([]float32, N*OC*outL)
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			for ocLocal := 0; ocLocal < ocPerGroup; ocLocal++ {
				absOC := g*ocPerGroup + ocLocal
				for p := 0; p < outL; p++ {
					sum := 0.0
					if biasData != nil {
						sum = float64(biasData[absOC])
					}
					for icLocal := 0; icLocal < icPerGroup; icLocal++ {
						absIC := g*icPerGroup + icLocal
						for k := 0; k < K; k++ {
							inPos := p*stride - padLeft + k*dilation
							if inPos < 0 || inPos >= L {
								continue
							}
							xv := xData[(n*C+absIC)*L+inPos]
							wv := wData[(absOC*icPerGroup+icLocal)*K+k]
							sum += float64(xv) * float64(wv)
						}
					}
					out[(n*OC+absOC)*outL+p] = float32(sum)
				}
			}
		}
	}
	return out
}

func conv1dTestMaxAbs(got, want []float32) float64 {
	maxAbs := 0.0
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); d > maxAbs {
			maxAbs = d
		}
	}
	return maxAbs
}

func conv1dTestNode(stride, dilation, padLeft, padRight, group int) *ir.Node {
	return makeNode("Conv", map[string]ir.AttrValue{
		"strides":   ir.AttrInts{Value: []int64{int64(stride)}},
		"dilations": ir.AttrInts{Value: []int64{int64(dilation)}},
		"pads":      ir.AttrInts{Value: []int64{int64(padLeft), int64(padRight)}},
		"group":     ir.AttrInt{Value: int64(group)},
	})
}

var conv1dTestCases = []conv1dTestCase{
	// 基础与 K=1/3/5
	{name: "basic_k3", N: 1, C: 1, L: 5, OC: 1, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: false},
	{name: "k1_nopad", N: 1, C: 3, L: 7, OC: 2, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
	{name: "k1_pad", N: 1, C: 3, L: 7, OC: 2, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "k5_pad", N: 1, C: 2, L: 9, OC: 2, K: 5, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 2, bias: true},
	// stride / dilation / 非对称 pad
	{name: "stride2", N: 1, C: 3, L: 11, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "stride3_dil2", N: 1, C: 4, L: 13, OC: 3, K: 3, group: 1, stride: 3, dilation: 2, padLeft: 2, padRight: 1, bias: true},
	{name: "asym_pad", N: 1, C: 2, L: 8, OC: 2, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 0, bias: true},
	{name: "dil3_pad", N: 1, C: 3, L: 20, OC: 2, K: 3, group: 1, stride: 1, dilation: 3, padLeft: 3, padRight: 3, bias: true},
	{name: "k7", N: 1, C: 6, L: 20, OC: 5, K: 7, group: 1, stride: 1, dilation: 1, padLeft: 3, padRight: 3, bias: true},
	{name: "k11", N: 1, C: 4, L: 25, OC: 3, K: 11, group: 1, stride: 1, dilation: 1, padLeft: 5, padRight: 5, bias: true},
	// 负 pad（裁剪）
	{name: "neg_pad_crop", N: 1, C: 2, L: 10, OC: 2, K: 3, group: 1, stride: 1, dilation: 1, padLeft: -2, padRight: -3, bias: true},
	{name: "neg_pad_stride", N: 2, C: 3, L: 12, OC: 2, K: 5, group: 1, stride: 2, dilation: 1, padLeft: -1, padRight: -2, bias: true},
	{name: "crop_mixed", N: 1, C: 2, L: 10, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: -2, bias: true},
	// group / depthwise
	{name: "group2", N: 1, C: 4, L: 9, OC: 6, K: 3, group: 2, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "group2_stride_dil", N: 2, C: 4, L: 17, OC: 6, K: 5, group: 2, stride: 2, dilation: 2, padLeft: 3, padRight: 2, bias: true},
	{name: "depthwise", N: 1, C: 8, L: 15, OC: 8, K: 7, group: 8, stride: 1, dilation: 1, padLeft: 3, padRight: 3, bias: true},
	{name: "depthwise_stride", N: 2, C: 8, L: 16, OC: 8, K: 5, group: 8, stride: 2, dilation: 2, padLeft: 2, padRight: 2, bias: true},
	// N 维 batch
	{name: "batch_group2", N: 3, C: 4, L: 11, OC: 6, K: 3, group: 2, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	// 较大形状：触发 tiled GEMM、B 面板 packing 与输出通道行并行（work>500k）
	{name: "large_dense", N: 1, C: 8, L: 400, OC: 64, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "large_group", N: 1, C: 8, L: 200, OC: 16, K: 3, group: 2, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "depthwise_large", N: 1, C: 32, L: 512, OC: 32, K: 7, group: 32, stride: 1, dilation: 1, padLeft: 3, padRight: 3, bias: true},
	{name: "large_dil", N: 1, C: 6, L: 300, OC: 32, K: 5, group: 1, stride: 1, dilation: 3, padLeft: 6, padRight: 6, bias: true},
}

// TestConv1DFastPath 在默认/关闭 SIMD/关闭 tiled/关闭并行四种配置下比较
// conv1d 快速路径与 float64 参考，覆盖 stride/dilation/pad/group/bias/尾块。
func TestConv1DFastPath(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()

	kcDefault := DefaultKernelConfig()
	kcNoSIMD := DefaultKernelConfig()
	kcNoSIMD.UseSIMD = false
	kcNoTiled := DefaultKernelConfig()
	kcNoTiled.UseTiledGEMM = false
	kcSerial := DefaultKernelConfig()
	kcSerial.UseParallelConv = false
	kcSerial.MaxThreads = 1

	configs := []struct {
		name string
		kc   *KernelConfig
	}{
		{"default", kcDefault},
		{"UseSIMD=false", kcNoSIMD},
		{"UseTiledGEMM=false", kcNoTiled},
		{"UseParallelConv=false", kcSerial},
	}

	const tol = 3e-4
	for ci, tc := range conv1dTestCases {
		t.Run(tc.name, func(t *testing.T) {
			icPerGroup := tc.C / tc.group
			ocPerGroup := tc.OC / tc.group
			effK := (tc.K-1)*tc.dilation + 1
			outL := (tc.L+tc.padLeft+tc.padRight-effK)/tc.stride + 1
			if outL <= 0 {
				t.Fatalf("bad test case: outL=%d", outL)
			}
			rng := rand.New(rand.NewSource(int64(7000 + ci)))
			xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
			wData := conv1dTestRandom(rng, tc.OC*icPerGroup*tc.K)
			var bData []float32
			if tc.bias {
				bData = conv1dTestRandom(rng, tc.OC)
			}
			ref := conv1dTestRef(xData, wData, bData,
				tc.N, tc.C, tc.L, tc.OC, tc.K, tc.group, icPerGroup, ocPerGroup,
				tc.stride, tc.dilation, tc.padLeft, outL)
			wantShape := tensor.Shape{tc.N, tc.OC, outL}

			for _, cfg := range configs {
				activeConvConfig = cfg.kc
				x := tensor.NewDense[float32](tensor.Shape{tc.N, tc.C, tc.L}, append([]float32(nil), xData...))
				w := tensor.NewDense[float32](tensor.Shape{tc.OC, icPerGroup, tc.K}, append([]float32(nil), wData...))
				var b *tensor.Dense[float32]
				if bData != nil {
					b = tensor.NewDense[float32](tensor.Shape{tc.OC}, append([]float32(nil), bData...))
				}
				node := conv1dTestNode(tc.stride, tc.dilation, tc.padLeft, tc.padRight, tc.group)
				out, err := conv1d(x, w, b, node)
				if err != nil {
					t.Fatalf("%s: conv1d: %v", cfg.name, err)
				}
				if !out.Shape().Equal(wantShape) {
					t.Fatalf("%s: shape got %v want %v", cfg.name, out.Shape(), wantShape)
				}
				maxAbs := conv1dTestMaxAbs(out.Data(), ref)
				if maxAbs > tol {
					t.Errorf("%s: conv1d maxAbs=%.6g > %g", cfg.name, maxAbs, tol)
				}
				if cfg.name == "default" {
					t.Logf("outL=%d icPerGroup=%d ocPerGroup=%d maxAbs=%.3g", outL, icPerGroup, ocPerGroup, maxAbs)
				}
			}
		})
	}
}

// TestConv1DNonFloat32Fallback 确认 float64 仍走原有标量路径且结果正确。
func TestConv1DNonFloat32Fallback(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()
	activeConvConfig = DefaultKernelConfig()

	x := tensor.NewDense[float64](tensor.Shape{1, 1, 3}, []float64{1, 2, 3})
	w := tensor.NewDense[float64](tensor.Shape{1, 1, 3}, []float64{1, 2, 1})
	b := tensor.NewDense[float64](tensor.Shape{1}, []float64{0.5})
	node := conv1dTestNode(1, 1, 1, 1, 1)
	out, err := conv1d(x, w, b, node)
	if err != nil {
		t.Fatal(err)
	}
	// L=3, pad=1, K=3 => outL=3；窗口越界位置补 0。
	want := []float64{4.5, 8.5, 8.5}
	if !out.Shape().Equal(tensor.Shape{1, 1, 3}) {
		t.Fatalf("shape got %v", out.Shape())
	}
	for i, wv := range want {
		if math.Abs(out.Data()[i]-wv) > 1e-12 {
			t.Errorf("float64 conv1d[%d]=%v want %v", i, out.Data()[i], wv)
		}
	}
}

// TestConv1DFusedConvReLU 确认 FusedConv 的 3D 输入走 conv1d 快速路径后
// activation epilogue 与输出形状仍正确。
func TestConv1DFusedConvReLU(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()
	activeConvConfig = DefaultKernelConfig()

	rng := rand.New(rand.NewSource(9001))
	const N, C, L, OC, K = 2, 4, 9, 6, 3
	padL, padR := 1, 1
	outL := L + padL + padR - K + 1
	xData := conv1dTestRandom(rng, N*C*L)
	wData := conv1dTestRandom(rng, OC*C*K)
	bData := conv1dTestRandom(rng, OC)
	ref := conv1dTestRef(xData, wData, bData, N, C, L, OC, K, 1, C, OC, 1, 1, padL, outL)
	for i := range ref {
		if ref[i] < 0 {
			ref[i] = 0
		}
	}
	node := makeNode("FusedConv", map[string]ir.AttrValue{
		"strides":    ir.AttrInts{Value: []int64{1}},
		"dilations":  ir.AttrInts{Value: []int64{1}},
		"pads":       ir.AttrInts{Value: []int64{int64(padL), int64(padR)}},
		"group":      ir.AttrInt{Value: 1},
		"activation": ir.AttrString{Value: "relu"},
	})
	out, err := opFusedConv(node, []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{N, C, L}, xData),
		tensor.NewDense[float32](tensor.Shape{OC, C, K}, wData),
		tensor.NewDense[float32](tensor.Shape{OC}, bData),
	})
	if err != nil {
		t.Fatal(err)
	}
	tOut := out[0].(*tensor.Dense[float32])
	if !tOut.Shape().Equal(tensor.Shape{N, OC, outL}) {
		t.Fatalf("FusedConv shape got %v want [%d %d %d]", tOut.Shape(), N, OC, outL)
	}
	if maxAbs := conv1dTestMaxAbs(tOut.Data(), ref); maxAbs > 3e-4 {
		t.Errorf("FusedConv ReLU maxAbs=%.6g > 3e-4", maxAbs)
	}
}
