package ops

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件覆盖 ConvTranspose1d 的 float32 GEMM + col2im 快速路径。
// 参考实现用 float64 累加，独立于 convTranspose1d 的标量/快速实现。

type convTranspose1dCase struct {
	name                  string
	N, C, L, OC, K, group int
	stride, dilation      int
	padLeft, padRight     int
	outPad                int
	outShape              int // 0 表示使用自然公式；>0 表示 output_shape 覆盖
	bias                  bool
}

// convTranspose1dTestRef 是 ONNX ConvTranspose 1-D 的 float64 累加参考实现。
// 权重布局 [C, OC/group, K]，输出 [N, OC, outL]；bias 作为输出初值。
func convTranspose1dTestRef(
	xData, wData, biasData []float32,
	N, C, L, OC, K, group, icPerGroup, ocPerGroup,
	stride, dilation, padLeft, outL int,
) []float32 {
	acc := make([]float64, N*OC*outL)
	if biasData != nil {
		for n := 0; n < N; n++ {
			for oc := 0; oc < OC; oc++ {
				base := (n*OC + oc) * outL
				for p := 0; p < outL; p++ {
					acc[base+p] = float64(biasData[oc])
				}
			}
		}
	}
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			for ocLocal := 0; ocLocal < ocPerGroup; ocLocal++ {
				absOC := g*ocPerGroup + ocLocal
				for icLocal := 0; icLocal < icPerGroup; icLocal++ {
					absIC := g*icPerGroup + icLocal
					for inPos := 0; inPos < L; inPos++ {
						xv := float64(xData[(n*C+absIC)*L+inPos])
						for k := 0; k < K; k++ {
							outPos := inPos*stride - padLeft + k*dilation
							if outPos < 0 || outPos >= outL {
								continue
							}
							wv := float64(wData[(absIC*ocPerGroup+ocLocal)*K+k])
							acc[(n*OC+absOC)*outL+outPos] += xv * wv
						}
					}
				}
			}
		}
	}
	out := make([]float32, len(acc))
	for i, v := range acc {
		out[i] = float32(v)
	}
	return out
}

func convTranspose1dTestNode(tc convTranspose1dCase) *ir.Node {
	attrs := map[string]ir.AttrValue{
		"strides":        ir.AttrInts{Value: []int64{int64(tc.stride)}},
		"dilations":      ir.AttrInts{Value: []int64{int64(tc.dilation)}},
		"pads":           ir.AttrInts{Value: []int64{int64(tc.padLeft), int64(tc.padRight)}},
		"output_padding": ir.AttrInts{Value: []int64{int64(tc.outPad)}},
		"group":          ir.AttrInt{Value: int64(tc.group)},
	}
	if tc.outShape > 0 {
		attrs["output_shape"] = ir.AttrInts{Value: []int64{int64(tc.outShape)}}
	}
	return makeNode("ConvTranspose", attrs)
}

var convTranspose1dCases = []convTranspose1dCase{
	// 基础：K=1/2/3/5/8/16，stride=1/2/3/8
	{name: "s1_k1", N: 1, C: 2, L: 5, OC: 3, K: 1, group: 1, stride: 1, dilation: 1, bias: true},
	{name: "s2_k2", N: 1, C: 3, L: 4, OC: 2, K: 2, group: 1, stride: 2, dilation: 1, bias: true},
	{name: "s2_k3_pad1", N: 1, C: 1, L: 2, OC: 1, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "s3_k5", N: 1, C: 2, L: 5, OC: 3, K: 5, group: 1, stride: 3, dilation: 1, padLeft: 2, padRight: 1, bias: true},
	// TTS 主要形状：stride=8, K=16, pads=4
	{name: "tts_s8_k16", N: 1, C: 4, L: 7, OC: 8, K: 16, group: 1, stride: 8, dilation: 1, padLeft: 4, padRight: 4, bias: true},
	{name: "tts_s8_k16_outpad", N: 1, C: 4, L: 7, OC: 8, K: 16, group: 1, stride: 8, dilation: 1, padLeft: 4, padRight: 4, outPad: 1, bias: true},
	// dilation / 非对称 pad
	{name: "dil2", N: 1, C: 3, L: 6, OC: 4, K: 3, group: 1, stride: 2, dilation: 2, padLeft: 1, padRight: 1, bias: true},
	{name: "dil3", N: 1, C: 2, L: 5, OC: 3, K: 3, group: 1, stride: 1, dilation: 3, padLeft: 2, padRight: 3, bias: true},
	{name: "asym_pad", N: 1, C: 2, L: 5, OC: 3, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 0, bias: true},
	{name: "neg_pad", N: 1, C: 2, L: 4, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, padLeft: -1, padRight: -1, bias: true},
	// output_padding / output_shape
	{name: "outpad1", N: 1, C: 2, L: 4, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, outPad: 1, bias: false},
	{name: "outshape_larger", N: 1, C: 2, L: 4, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, outShape: 12, bias: true},
	{name: "outshape_smaller", N: 1, C: 2, L: 4, OC: 2, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, outShape: 5, bias: true},
	// group：icPerGroup/ocPerGroup 各种组合
	{name: "group2", N: 1, C: 4, L: 5, OC: 6, K: 3, group: 2, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "group2_oc2ic2", N: 1, C: 4, L: 5, OC: 4, K: 3, group: 2, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "group_eq_c", N: 1, C: 3, L: 4, OC: 3, K: 3, group: 3, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	// N>1 / L=1 / 边界 tail
	{name: "batch2", N: 2, C: 2, L: 5, OC: 4, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	{name: "L1_stride3", N: 1, C: 2, L: 1, OC: 3, K: 5, group: 1, stride: 3, dilation: 2, padLeft: 2, padRight: 2, bias: true},
	{name: "batch_group2", N: 2, C: 4, L: 6, OC: 6, K: 3, group: 2, stride: 2, dilation: 1, padLeft: 1, padRight: 0, bias: true},
	// 较大形状：触发并行 GEMM / col2im 并行（work > 500k）
	{name: "large_s2", N: 1, C: 16, L: 128, OC: 32, K: 8, group: 1, stride: 2, dilation: 1, padLeft: 3, padRight: 3, bias: true},
	{name: "large_s8_k16", N: 1, C: 32, L: 32, OC: 64, K: 16, group: 1, stride: 8, dilation: 1, padLeft: 4, padRight: 4, bias: true},
}

// TestConvTranspose1DFastPath 在默认、关闭 SIMD、关闭 tiled、关闭
// ConvTranspose GEMM、关闭并行五种配置下比较快速/标量路径与 float64 参考。
func TestConvTranspose1DFastPath(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()

	kcDefault := DefaultKernelConfig()
	kcNoSIMD := DefaultKernelConfig()
	kcNoSIMD.UseSIMD = false
	kcNoTiled := DefaultKernelConfig()
	kcNoTiled.UseTiledGEMM = false
	kcNaive := DefaultKernelConfig()
	kcNaive.UseConvTransposeGEMM = false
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
		{"UseConvTransposeGEMM=false", kcNaive},
		{"UseParallelConv=false", kcSerial},
	}

	const tol = 3e-4
	for ci, tc := range convTranspose1dCases {
		t.Run(tc.name, func(t *testing.T) {
			icPerGroup := tc.C / tc.group
			ocPerGroup := tc.OC / tc.group
			outL := tc.stride*(tc.L-1) + tc.outPad + (tc.K-1)*tc.dilation + 1 - tc.padLeft - tc.padRight
			if tc.outShape > 0 {
				outL = tc.outShape
			}
			if outL <= 0 {
				t.Fatalf("bad test case: outL=%d", outL)
			}
			rng := rand.New(rand.NewSource(int64(11000 + ci)))
			xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
			wData := conv1dTestRandom(rng, tc.C*ocPerGroup*tc.K)
			var bData []float32
			if tc.bias {
				bData = conv1dTestRandom(rng, tc.OC)
			}
			ref := convTranspose1dTestRef(xData, wData, bData,
				tc.N, tc.C, tc.L, tc.OC, tc.K, tc.group, icPerGroup, ocPerGroup,
				tc.stride, tc.dilation, tc.padLeft, outL)
			wantShape := tensor.Shape{tc.N, tc.OC, outL}
			node := convTranspose1dTestNode(tc)

			for _, cfg := range configs {
				activeConvConfig = cfg.kc
				x := tensor.NewDense[float32](tensor.Shape{tc.N, tc.C, tc.L}, append([]float32(nil), xData...))
				w := tensor.NewDense[float32](tensor.Shape{tc.C, ocPerGroup, tc.K}, append([]float32(nil), wData...))
				var b *tensor.Dense[float32]
				if bData != nil {
					b = tensor.NewDense[float32](tensor.Shape{tc.OC}, append([]float32(nil), bData...))
				}
				out, err := convTranspose1d(x, w, b, node)
				if err != nil {
					t.Fatalf("%s: convTranspose1d: %v", cfg.name, err)
				}
				if !out.Shape().Equal(wantShape) {
					t.Fatalf("%s: shape got %v want %v", cfg.name, out.Shape(), wantShape)
				}
				maxAbs := conv1dTestMaxAbs(out.Data(), ref)
				if maxAbs > tol {
					t.Errorf("%s: maxAbs=%.6g > %g", cfg.name, maxAbs, tol)
				}
				if cfg.name == "default" {
					t.Logf("outL=%d icPerGroup=%d ocPerGroup=%d maxAbs=%.3g", outL, icPerGroup, ocPerGroup, maxAbs)
				}
			}
		})
	}
}

// TestConvTranspose1DNonFloat32Fallback 确认 float64 仍走原标量路径。
func TestConvTranspose1DNonFloat32Fallback(t *testing.T) {
	oldCfg := activeConvConfig
	defer func() { activeConvConfig = oldCfg }()
	activeConvConfig = DefaultKernelConfig()

	x := tensor.NewDense[float64](tensor.Shape{1, 1, 2}, []float64{1, 2})
	w := tensor.NewDense[float64](tensor.Shape{1, 1, 3}, []float64{1, 2, 1})
	b := tensor.NewDense[float64](tensor.Shape{1}, []float64{0.5})
	node := makeNode("ConvTranspose", map[string]ir.AttrValue{
		"strides":        ir.AttrInts{Value: []int64{2}},
		"pads":           ir.AttrInts{Value: []int64{1, 1}},
		"dilations":      ir.AttrInts{Value: []int64{1}},
		"output_padding": ir.AttrInts{Value: []int64{0}},
		"group":          ir.AttrInt{Value: 1},
	})
	out, err := convTranspose1d(x, w, b, node)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2.5, 3.5, 4.5}
	if !out.Shape().Equal(tensor.Shape{1, 1, 3}) {
		t.Fatalf("shape got %v", out.Shape())
	}
	for i, wv := range want {
		if math.Abs(out.Data()[i]-wv) > 1e-12 {
			t.Errorf("float64 convTranspose1d[%d]=%v want %v", i, out.Data()[i], wv)
		}
	}
}
