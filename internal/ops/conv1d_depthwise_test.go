package ops

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件覆盖 1-D depthwise 卷积（group == C、icPerGroup == 1）的
// 直接逐通道内核：stride/dilation/正负 pad/ocPerGroup>1/bias/尾块，
// 以及 UseDepthwiseKernel=false 时回退 im2col+GEMM 的一致性。

type conv1dDepthwiseCase struct {
	name                  string
	N, C, L, OC, K, group int
	stride, dilation      int
	padLeft, padRight     int
	bias                  bool
}

var conv1dDepthwiseCases = []conv1dDepthwiseCase{
	// MeloTTS SDP 的典型形状：C=OC=group=192, K=3, stride=1, pad=dilation
	{name: "tts_dil1", N: 1, C: 192, L: 64, OC: 192, K: 3, group: 192, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "tts_dil3", N: 1, C: 192, L: 64, OC: 192, K: 3, group: 192, stride: 1, dilation: 3, padLeft: 3, padRight: 3, bias: true},
	{name: "tts_dil9", N: 1, C: 192, L: 128, OC: 192, K: 3, group: 192, stride: 1, dilation: 9, padLeft: 9, padRight: 9, bias: true},
	// 大 L：触发按 N*OC 并行（work > 250k）
	{name: "tts_large", N: 1, C: 192, L: 1024, OC: 192, K: 3, group: 192, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	// 其它 K / stride / dilation / pad
	{name: "k1_stride2", N: 1, C: 6, L: 7, OC: 6, K: 1, group: 6, stride: 2, dilation: 1, padLeft: 0, padRight: 0, bias: true},
	{name: "k5_stride2_dil2", N: 1, C: 8, L: 17, OC: 8, K: 5, group: 8, stride: 2, dilation: 2, padLeft: 3, padRight: 2, bias: true},
	{name: "asym_pad", N: 1, C: 4, L: 10, OC: 4, K: 3, group: 4, stride: 1, dilation: 1, padLeft: 2, padRight: 0, bias: true},
	{name: "neg_pad", N: 1, C: 4, L: 10, OC: 4, K: 3, group: 4, stride: 1, dilation: 1, padLeft: -1, padRight: -2, bias: true},
	{name: "no_bias", N: 1, C: 8, L: 13, OC: 8, K: 3, group: 8, stride: 2, dilation: 3, padLeft: 4, padRight: 4, bias: false},
	{name: "batch_N3", N: 3, C: 8, L: 11, OC: 8, K: 3, group: 8, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	// ocPerGroup = OC/group > 1：同一输入通道产生多个输出通道
	{name: "ocPerGroup2", N: 2, C: 4, L: 9, OC: 8, K: 3, group: 4, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "ocPerGroup3_dil2", N: 1, C: 3, L: 12, OC: 9, K: 3, group: 3, stride: 1, dilation: 2, padLeft: 2, padRight: 2, bias: true},
}

// TestConv1DDepthwiseFastPath 比较 depthwise 直接内核与 float64 参考；
// 同时覆盖 UseDepthwiseKernel=false 的通用 im2col+GEMM 回退和各内核开关。
func TestConv1DDepthwiseFastPath(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()

	kcDefault := DefaultKernelConfig()
	kcNoDepthwise := DefaultKernelConfig()
	kcNoDepthwise.UseDepthwiseKernel = false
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
		{"UseDepthwiseKernel=false", kcNoDepthwise},
		{"UseSIMD=false", kcNoSIMD},
		{"UseTiledGEMM=false", kcNoTiled},
		{"UseParallelConv=false", kcSerial},
	}

	const tol = 3e-4
	for ci, tc := range conv1dDepthwiseCases {
		t.Run(tc.name, func(t *testing.T) {
			icPerGroup := tc.C / tc.group
			ocPerGroup := tc.OC / tc.group
			if icPerGroup != 1 {
				t.Fatalf("test case must be depthwise: icPerGroup=%d", icPerGroup)
			}
			effK := (tc.K-1)*tc.dilation + 1
			outL := (tc.L+tc.padLeft+tc.padRight-effK)/tc.stride + 1
			if outL <= 0 {
				t.Fatalf("bad test case: outL=%d", outL)
			}
			rng := rand.New(rand.NewSource(int64(13000 + ci)))
			xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
			// conv1d 权重布局 [OC, IC/group, K] = [OC, 1, K]。
			wData := conv1dTestRandom(rng, tc.OC*icPerGroup*tc.K)
			var bData []float32
			if tc.bias {
				bData = conv1dTestRandom(rng, tc.OC)
			}
			ref := conv1dTestRef(xData, wData, bData,
				tc.N, tc.C, tc.L, tc.OC, tc.K, tc.group, icPerGroup, ocPerGroup,
				tc.stride, tc.dilation, tc.padLeft, outL)
			wantShape := tensor.Shape{tc.N, tc.OC, outL}
			node := conv1dTestNode(tc.stride, tc.dilation, tc.padLeft, tc.padRight, tc.group)

			for _, cfg := range configs {
				activeConvConfig = cfg.kc
				x := tensor.NewDense[float32](tensor.Shape{tc.N, tc.C, tc.L}, append([]float32(nil), xData...))
				w := tensor.NewDense[float32](tensor.Shape{tc.OC, icPerGroup, tc.K}, append([]float32(nil), wData...))
				var b *tensor.Dense[float32]
				if bData != nil {
					b = tensor.NewDense[float32](tensor.Shape{tc.OC}, append([]float32(nil), bData...))
				}
				out, err := conv1d(x, w, b, node)
				if err != nil {
					t.Fatalf("%s: conv1d: %v", cfg.name, err)
				}
				if !out.Shape().Equal(wantShape) {
					t.Fatalf("%s: shape got %v want %v", cfg.name, out.Shape(), wantShape)
				}
				maxAbs := conv1dTestMaxAbs(out.Data(), ref)
				if maxAbs > tol {
					t.Errorf("%s: maxAbs=%.6g > %g", cfg.name, maxAbs, tol)
				}
				if cfg.name == "default" {
					t.Logf("outL=%d ocPerGroup=%d maxAbs=%.3g", outL, ocPerGroup, maxAbs)
				}
			}
		})
	}
}

// TestConv1DFusedConvDepthwise 确认 FusedConv 的 3D depthwise Conv1d 在
// stride/pad/dilation/group/bias 与 ReLU epilogue 下形状和数值正确。
func TestConv1DFusedConvDepthwise(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()
	activeConvConfig = DefaultKernelConfig()

	rng := rand.New(rand.NewSource(15000))
	const N, C, L, OC, K, group = 2, 8, 11, 8, 3, 8
	const stride, dilation, padLeft, padRight = 2, 2, 2, 2
	effK := (K-1)*dilation + 1
	outL := (L+padLeft+padRight-effK)/stride + 1
	xData := conv1dTestRandom(rng, N*C*L)
	wData := conv1dTestRandom(rng, OC*K) // [OC, 1, K]
	bData := conv1dTestRandom(rng, OC)
	ref := conv1dTestRef(xData, wData, bData,
		N, C, L, OC, K, group, 1, OC/group,
		stride, dilation, padLeft, outL)
	for i := range ref {
		if ref[i] < 0 {
			ref[i] = 0
		}
	}
	node := makeNode("FusedConv", map[string]ir.AttrValue{
		"strides":    ir.AttrInts{Value: []int64{stride}},
		"dilations":  ir.AttrInts{Value: []int64{dilation}},
		"pads":       ir.AttrInts{Value: []int64{padLeft, padRight}},
		"group":      ir.AttrInt{Value: group},
		"activation": ir.AttrString{Value: "relu"},
	})
	out, err := opFusedConv(node, []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{N, C, L}, xData),
		tensor.NewDense[float32](tensor.Shape{OC, 1, K}, wData),
		tensor.NewDense[float32](tensor.Shape{OC}, bData),
	})
	if err != nil {
		t.Fatal(err)
	}
	tOut := out[0].(*tensor.Dense[float32])
	if !tOut.Shape().Equal(tensor.Shape{N, OC, outL}) {
		t.Fatalf("FusedConv depthwise shape got %v want [%d %d %d]", tOut.Shape(), N, OC, outL)
	}
	if maxAbs := conv1dTestMaxAbs(tOut.Data(), ref); maxAbs > 3e-4 {
		t.Errorf("FusedConv depthwise ReLU maxAbs=%.6g > 3e-4", maxAbs)
	}
	if math.IsNaN(float64(tOut.Data()[0])) {
		t.Fatal("unexpected NaN")
	}
}
