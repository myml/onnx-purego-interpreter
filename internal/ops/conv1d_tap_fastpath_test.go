package ops

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件覆盖第四阶段的 conv1d 数据搬运/布局快速路径：
//   - tap 融合（stride=1、group=1；outL%8!=0 时内部补齐到 8 列）
//   - 旧 im2col + GEMM 路径（关闭开关；也用于 stride!=1/group!=1）
// 对照 float64 参考、旧路径以及多次调用一致性。默认构建下 SIMD 开关不生效，
// 各模式都回退旧标量路径，测试仍应通过。

func conv1dTapTestCases() []conv1dTestCase {
	return []conv1dTestCase{
		// outL 为 8 的倍数：tap 融合路径（含 padding/dilation/负 pad/K=1/batch）。
		{name: "tap_k3_16", N: 1, C: 8, L: 40, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_k5_large", N: 1, C: 16, L: 200, OC: 64, K: 5, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 2, bias: true},
		{name: "tap_dil3", N: 1, C: 8, L: 120, OC: 24, K: 3, group: 1, stride: 1, dilation: 3, padLeft: 3, padRight: 3, bias: true},
		{name: "tap_negpad", N: 1, C: 8, L: 64, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: -2, padRight: -4, bias: true},
		{name: "tap_k1_pad", N: 1, C: 8, L: 33, OC: 12, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 3, padRight: 4, bias: true},
		{name: "tap_batch", N: 2, C: 8, L: 80, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc_tail", N: 1, C: 8, L: 40, OC: 6, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc1", N: 1, C: 8, L: 40, OC: 1, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_parallel_oc160", N: 1, C: 16, L: 96, OC: 160, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		// OC 行尾组合：5=4+1、7=6+1、11=6+4+1、29/35 等（覆盖 6/4/2/1 行内核）。
		{name: "tap_oc5", N: 1, C: 8, L: 40, OC: 5, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc7", N: 1, C: 8, L: 40, OC: 7, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc11", N: 1, C: 8, L: 40, OC: 11, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc29", N: 1, C: 8, L: 40, OC: 29, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc35", N: 1, C: 8, L: 40, OC: 35, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc8_rem3", N: 1, C: 8, L: 40, OC: 8, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "tap_oc13_rem3", N: 1, C: 8, L: 40, OC: 13, K: 5, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 2, bias: true},
		{name: "tap_oc18_rem3_k7", N: 1, C: 8, L: 43, OC: 18, K: 7, group: 1, stride: 1, dilation: 1, padLeft: 3, padRight: 3, bias: true},
		{name: "tap_nobias_k5", N: 1, C: 8, L: 40, OC: 8, K: 5, group: 1, stride: 1, dilation: 1, padLeft: 2, padRight: 2, bias: false},
		{name: "tap_nobias_padded", N: 1, C: 8, L: 43, OC: 13, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: false},
		// 并行 + 自适应分组：OC=16、workers=4 时 6 行只有 3 组，应回退 4 行组；
		// OC=32 时 6 行有 6 组，走 6 行组 + 2 行尾。
		{name: "tap_oc16_par4", N: 1, C: 16, L: 200, OC: 16, K: 11, group: 1, stride: 1, dilation: 1, padLeft: 5, padRight: 5, bias: true},
		{name: "tap_oc32_par4", N: 1, C: 16, L: 200, OC: 32, K: 11, group: 1, stride: 1, dilation: 1, padLeft: 5, padRight: 5, bias: true},
		// 1x1 conv 接入 tap 内核：L%8==0（无复制）与 L%8!=0（padded scratch）。
		{name: "tap_k1_nopad8", N: 1, C: 8, L: 40, OC: 16, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
		{name: "tap_k1_nopad_tail", N: 1, C: 8, L: 43, OC: 6, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
		{name: "tap_k1_nopad_batch", N: 2, C: 8, L: 40, OC: 20, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
		{name: "tap_k1_oc8_rem3", N: 1, C: 8, L: 40, OC: 8, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
		{name: "tap_k1_oc13_rem3_tail", N: 1, C: 8, L: 43, OC: 13, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: true},
		{name: "tap_k1_nobias_tail", N: 1, C: 8, L: 43, OC: 8, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 0, padRight: 0, bias: false},
		// outL 非 8 的倍数：tap 融合的 padded scratch 列路径（含并行/负 pad/K=1）。
		{name: "padded_large", N: 1, C: 16, L: 203, OC: 64, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "padded_dil", N: 1, C: 8, L: 131, OC: 20, K: 5, group: 1, stride: 1, dilation: 2, padLeft: 4, padRight: 2, bias: true},
		{name: "padded_negpad", N: 1, C: 8, L: 70, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: -3, padRight: -5, bias: true},
		{name: "padded_k1_pad", N: 1, C: 8, L: 33, OC: 12, K: 1, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 2, bias: true},
		{name: "padded_batch", N: 2, C: 8, L: 83, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		// stride!=1 / group!=1：保持旧路径（depthwise 另有专用实现）。
		{name: "old_stride2", N: 1, C: 8, L: 81, OC: 16, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "old_group2", N: 1, C: 8, L: 81, OC: 16, K: 3, group: 2, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	}
}

type conv1dTapMode struct {
	name   string
	fused  bool
	narrow bool
	five   bool
	k1fast bool
}

func conv1dTapRun(t *testing.T, tc conv1dTestCase, mode conv1dTapMode) []float32 {
	t.Helper()
	oldFused, oldNarrow, oldFive, oldK1, oldCfg := conv1dFusedTapEnabled, conv1dTapNarrowTailsEnabled, conv1dTap5RowsEnabled, conv1dK1FastKernelEnabled, activeConvConfig
	defer func() {
		conv1dFusedTapEnabled, conv1dTapNarrowTailsEnabled, conv1dTap5RowsEnabled, conv1dK1FastKernelEnabled, activeConvConfig = oldFused, oldNarrow, oldFive, oldK1, oldCfg
	}()
	conv1dFusedTapEnabled = mode.fused
	conv1dTapNarrowTailsEnabled = mode.narrow
	conv1dTap5RowsEnabled = mode.five
	conv1dK1FastKernelEnabled = mode.k1fast
	activeConvConfig = DefaultKernelConfig()

	icPerGroup := tc.C / tc.group
	rng := rand.New(rand.NewSource(int64(41000 + len(tc.name))))
	xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
	wData := conv1dTestRandom(rng, tc.OC*icPerGroup*tc.K)
	var biasData []float32
	if tc.bias {
		biasData = conv1dTestRandom(rng, tc.OC)
	}
	inputs := []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{tc.N, tc.C, tc.L}, append([]float32(nil), xData...)),
		tensor.NewDense[float32](tensor.Shape{tc.OC, icPerGroup, tc.K}, append([]float32(nil), wData...)),
	}
	if tc.bias {
		inputs = append(inputs, tensor.NewDense[float32](tensor.Shape{tc.OC}, append([]float32(nil), biasData...)))
	}
	node := conv1dTestNode(tc.stride, tc.dilation, tc.padLeft, tc.padRight, tc.group)
	out, err := opConv(node, inputs)
	if err != nil {
		t.Fatalf("%s/%s: %v", tc.name, mode.name, err)
	}
	return append([]float32(nil), out[0].(*tensor.Dense[float32]).Data()...)
}

func TestConv1DTapFastPaths(t *testing.T) {
	modes := []conv1dTapMode{
		{name: "fused-5row-narrow", fused: true, narrow: true, five: true, k1fast: true},
		{name: "fused-5row-wide", fused: true, narrow: false, five: true, k1fast: true},
		{name: "fused-4row-k1gen", fused: true, narrow: false, five: false, k1fast: false},
		{name: "old-col", fused: false, narrow: true, five: true, k1fast: true},
	}
	const tol = 2e-4
	for _, tc := range conv1dTapTestCases() {
		icPerGroup := tc.C / tc.group
		ocPerGroup := tc.OC / tc.group
		effK := (tc.K-1)*tc.dilation + 1
		outL := (tc.L+tc.padLeft+tc.padRight-effK)/tc.stride + 1

		rng := rand.New(rand.NewSource(int64(41000 + len(tc.name))))
		xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
		wData := conv1dTestRandom(rng, tc.OC*icPerGroup*tc.K)
		var biasData []float32
		if tc.bias {
			biasData = conv1dTestRandom(rng, tc.OC)
		}
		ref := conv1dTestRef(xData, wData, biasData,
			tc.N, tc.C, tc.L, tc.OC, tc.K, tc.group, icPerGroup, ocPerGroup,
			tc.stride, tc.dilation, tc.padLeft, outL)

		outs := make(map[string][]float32, len(modes))
		for _, mode := range modes {
			got := conv1dTapRun(t, tc, mode)
			if len(got) != len(ref) {
				t.Fatalf("%s/%s: len %d want %d", tc.name, mode.name, len(got), len(ref))
			}
			if d := conv1dTestMaxAbs(got, ref); d > tol {
				t.Errorf("%s/%s: maxAbs=%.6g > %g", tc.name, mode.name, d, tol)
			}
			outs[mode.name] = got
		}
		// 同一路径多次调用应逐位一致（无隐藏状态/随机性）。
		again := conv1dTapRun(t, tc, modes[0])
		for i := range again {
			if math.Float32bits(again[i]) != math.Float32bits(outs[modes[0].name][i]) {
				t.Fatalf("%s: repeat call differs at %d: %v vs %v", tc.name, i, again[i], outs[modes[0].name][i])
			}
		}
		// 新路径与旧 col 路径的差值应远小于容差（通常逐位/1e-6 级）。
		if d := conv1dTestMaxAbs(outs[modes[0].name], outs["old-col"]); d > 1e-4 {
			t.Errorf("%s: tap vs old maxAbs=%.6g > 1e-4", tc.name, d)
		}
	}
}

// TestConv1DTapFallbackConfigs 验证关闭 SIMD / 关闭 tiled GEMM 时，新快速路径
// 不会启用，结果与 float64 参考一致（UseSIMD=false、UseTiledGEMM=false 回退）。
func TestConv1DTapFallbackConfigs(t *testing.T) {
	oldCfg, oldFused, oldNarrow, oldFive, oldK1 := activeConvConfig, conv1dFusedTapEnabled, conv1dTapNarrowTailsEnabled, conv1dTap5RowsEnabled, conv1dK1FastKernelEnabled
	defer func() {
		activeConvConfig, conv1dFusedTapEnabled, conv1dTapNarrowTailsEnabled, conv1dTap5RowsEnabled, conv1dK1FastKernelEnabled = oldCfg, oldFused, oldNarrow, oldFive, oldK1
	}()
	conv1dFusedTapEnabled = true
	conv1dTapNarrowTailsEnabled = true
	conv1dTap5RowsEnabled = true
	conv1dK1FastKernelEnabled = true

	kcNoSIMD := DefaultKernelConfig()
	kcNoSIMD.UseSIMD = false
	kcNoTiled := DefaultKernelConfig()
	kcNoTiled.UseTiledGEMM = false
	kcSerial := DefaultKernelConfig()
	kcSerial.UseParallelConv = false

	for _, tc := range []conv1dTestCase{
		{name: "fallback_fused", N: 1, C: 8, L: 40, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "fallback_padded", N: 1, C: 8, L: 43, OC: 16, K: 3, group: 1, stride: 1, dilation: 1, padLeft: 1, padRight: 1, bias: true},
		{name: "fallback_stride2", N: 1, C: 8, L: 81, OC: 16, K: 3, group: 1, stride: 2, dilation: 1, padLeft: 1, padRight: 1, bias: true},
	} {
		icPerGroup := tc.C / tc.group
		ocPerGroup := tc.OC / tc.group
		effK := (tc.K-1)*tc.dilation + 1
		outL := (tc.L+tc.padLeft+tc.padRight-effK)/tc.stride + 1
		rng := rand.New(rand.NewSource(int64(43000 + len(tc.name))))
		xData := conv1dTestRandom(rng, tc.N*tc.C*tc.L)
		wData := conv1dTestRandom(rng, tc.OC*icPerGroup*tc.K)
		biasData := conv1dTestRandom(rng, tc.OC)
		ref := conv1dTestRef(xData, wData, biasData,
			tc.N, tc.C, tc.L, tc.OC, tc.K, tc.group, icPerGroup, ocPerGroup,
			tc.stride, tc.dilation, tc.padLeft, outL)
		for _, cfg := range []struct {
			name string
			kc   *KernelConfig
		}{{"UseSIMD=false", kcNoSIMD}, {"UseTiledGEMM=false", kcNoTiled}, {"UseParallelConv=false", kcSerial}} {
			activeConvConfig = cfg.kc
			inputs := []tensor.Tensor{
				tensor.NewDense[float32](tensor.Shape{tc.N, tc.C, tc.L}, append([]float32(nil), xData...)),
				tensor.NewDense[float32](tensor.Shape{tc.OC, icPerGroup, tc.K}, append([]float32(nil), wData...)),
				tensor.NewDense[float32](tensor.Shape{tc.OC}, append([]float32(nil), biasData...)),
			}
			out, err := opConv(conv1dTestNode(tc.stride, tc.dilation, tc.padLeft, tc.padRight, tc.group), inputs)
			if err != nil {
				t.Fatalf("%s/%s: %v", tc.name, cfg.name, err)
			}
			got := out[0].(*tensor.Dense[float32]).Data()
			if d := conv1dTestMaxAbs(got, ref); d > 2e-4 {
				t.Errorf("%s/%s: maxAbs=%.6g > 2e-4", tc.name, cfg.name, d)
			}
		}
	}
}
