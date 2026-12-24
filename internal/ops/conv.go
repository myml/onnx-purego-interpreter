package ops

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

var float32ScratchPool sync.Pool

func getFloat32Scratch(size int) []float32 {
	if v := float32ScratchPool.Get(); v != nil {
		buf := v.([]float32)
		if cap(buf) >= size {
			return buf[:size]
		}
	}
	return make([]float32, size)
}

func putFloat32Scratch(buf []float32) {
	if buf == nil {
		return
	}
	float32ScratchPool.Put(buf[:0])
}

// activeKernelConfig is set by closure factories. nil means default (all enabled).
var activeConvConfig *KernelConfig

// convGemmF32 系は activeConvConfig.UseTiledGEMM を尊重して GEMM 実装を選ぶ。
// 無効時は microkernel/パッキング/列並列を使わず単純ループで計算する。
func convGemmF32(A, B, C []float32, M, N, K int) {
	if activeConvConfig.TiledGEMMEnabled() {
		gemmF32Auto(A, B, C, M, N, K, activeConvConfig)
	} else {
		gemmF32Simple(A, B, C, M, N, K)
	}
}

func convGemmF32WithBias(A, B, C []float32, M, N, K int, bias []float32) {
	if activeConvConfig.TiledGEMMEnabled() {
		gemmF32WithBiasAuto(A, B, C, M, N, K, bias, activeConvConfig)
		return
	}
	gemmF32Simple(A, B, C, M, N, K)
	for i := 0; i < M; i++ {
		bv := bias[i]
		cRow := C[i*N : i*N+N : i*N+N] // BCE
		for j := 0; j < N; j++ {
			cRow[j] += bv
		}
	}
}

func convGemmF32ParallelCols(A, B, C []float32, M, N, K, maxWorkers int) {
	if activeConvConfig.TiledGEMMEnabled() {
		gemmF32ParallelColsAuto(A, B, C, M, N, K, maxWorkers, activeConvConfig)
		return
	}
	gemmF32Simple(A, B, C, M, N, K)
}

func makeConv(kc *KernelConfig) OpFunc {
	return func(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
		activeConvConfig = kc
		return opConv(node, inputs)
	}
}
func makeFusedConv(kc *KernelConfig) OpFunc {
	return func(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
		activeConvConfig = kc
		return opFusedConv(node, inputs)
	}
}
func makeConvTranspose(kc *KernelConfig) OpFunc {
	return func(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
		activeConvConfig = kc
		return opConvTranspose(node, inputs)
	}
}

// opFusedConv handles Conv with fused activation (relu, clip).
func opFusedConv(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	results, err := opConv(node, inputs)
	if err != nil {
		return nil, err
	}

	activation := node.GetAttrString("activation", "none")
	postScale := node.GetAttrFloat("post_scale", 1)
	postBias := node.GetAttrFloat("post_bias", 0)

	// float32 の epilogue は要素独立なので大きなテンソルでは並列化する。
	// minLen は演算の重さに応じた並列化閾値(軽量なクランプ系は大きめ)。
	epilogueF32With := func(minLen int, data []float32, fn func(v float32) float32) {
		workers := 1
		if len(data) >= minLen && (activeConvConfig == nil || activeConvConfig.UseParallelConv) {
			workers = activeConvConfig.Workers()
		}
		forEachRangeParallel(len(data), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				data[i] = fn(data[i])
			}
		})
	}
	// 軽量(クランプ・積和)系: 帯域律速のため大きなテンソルのみ並列化
	epilogueF32 := func(data []float32, fn func(v float32) float32) {
		epilogueF32With(cheapParallelMin, data, fn)
	}
	// SIMD epilogue 用の worker 数。0 は SIMD 不使用（UseSIMD=false / 非 SIMD
	// ビルド）を意味し、呼び出し側は既存の epilogueF32 にフォールバックする。
	simdEpilogueWorkers := func(minLen int, data []float32) int {
		if activeConvConfig == nil || !activeConvConfig.SIMDEnabled() {
			return 0
		}
		if len(data) >= minLen && (activeConvConfig == nil || activeConvConfig.UseParallelConv) {
			return activeConvConfig.Workers()
		}
		return 1
	}
	// 重量(exp 等)系: 計算律速のため小さめの閾値で並列化
	epilogueF32Heavy := func(data []float32, fn func(v float32) float32) {
		epilogueF32With(elementwiseParallelMin, data, fn)
	}

	switch activation {
	case "relu":
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			data := t.Data()
			if w := simdEpilogueWorkers(cheapParallelMin, data); w > 0 && simdReluInplaceF32(data, w) {
				// SIMD 已原地完成
			} else {
				epilogueF32(data, func(v float32) float32 {
					if v < 0 {
						return 0
					}
					return v
				})
			}
		case *tensor.Dense[float64]:
			data := t.Data()
			for i, v := range data {
				if v < 0 {
					data[i] = 0
				}
			}
		}
	case "clip":
		clipMin := node.GetAttrFloat("clip_min", 0)
		clipMax := node.GetAttrFloat("clip_max", 6) // ReLU6 default
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			data := t.Data()
			if w := simdEpilogueWorkers(cheapParallelMin, data); w > 0 && simdClipInplaceF32(data, clipMin, clipMax, w) {
				// SIMD 已原地完成
			} else {
				epilogueF32(data, func(v float32) float32 {
					if v < clipMin {
						return clipMin
					}
					if v > clipMax {
						return clipMax
					}
					return v
				})
			}
		}
	case "silu":
		// SiLU (Swish): x * sigmoid(x) = x / (1 + exp(-x))
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			epilogueF32Heavy(t.Data(), func(v float32) float32 {
				return v * float32(1.0/(1.0+math.Exp(-float64(v))))
			})
		case *tensor.Dense[float64]:
			data := t.Data()
			for i, v := range data {
				data[i] = v / (1.0 + math.Exp(-v))
			}
		}
	case "hardswish":
		// HardSwish: x * clip(x+3, 0, 6) / 6
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			epilogueF32(t.Data(), func(v float32) float32 {
				hsig := float32(math.Min(math.Max(float64(v+3), 0), 6) / 6.0)
				return v * hsig
			})
		case *tensor.Dense[float64]:
			data := t.Data()
			for i, v := range data {
				data[i] = v * (math.Min(math.Max(v+3, 0), 6) / 6.0)
			}
		}
	case "leakyrelu":
		alpha := node.GetAttrFloat("leakyrelu_alpha", 0.01)
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			data := t.Data()
			if w := simdEpilogueWorkers(cheapParallelMin, data); w > 0 && simdLeakyReluInplaceF32(data, alpha, w) {
				// SIMD 已原地完成
			} else {
				epilogueF32(data, func(v float32) float32 {
					if v < 0 {
						return v * alpha
					}
					return v
				})
			}
		case *tensor.Dense[float64]:
			data := t.Data()
			a64 := float64(alpha)
			for i, v := range data {
				if v < 0 {
					data[i] = v * a64
				}
			}
		}
	}

	if postScale != 1 || postBias != 0 {
		switch t := results[0].(type) {
		case *tensor.Dense[float32]:
			data := t.Data()
			if w := simdEpilogueWorkers(cheapParallelMin, data); w > 0 && simdAffineInplaceF32(data, postScale, postBias, w) {
				// SIMD 已原地完成
			} else {
				epilogueF32(data, func(v float32) float32 {
					return v*postScale + postBias
				})
			}
		case *tensor.Dense[float64]:
			data := t.Data()
			s, b := float64(postScale), float64(postBias)
			for i, v := range data {
				data[i] = v*s + b
			}
		}
	}

	return results, nil
}

func opConv(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		w := inputs[1].(*tensor.Dense[float32])
		var b *tensor.Dense[float32]
		if len(inputs) > 2 && inputs[2] != nil {
			b = inputs[2].(*tensor.Dense[float32])
		}
		var (
			out *tensor.Dense[float32]
			err error
		)
		switch x.Shape().NDim() {
		case 3:
			out, err = conv1d(x, w, b, node)
		default:
			out, err = conv2d(x, w, b, node)
		}
		if err != nil {
			return nil, fmt.Errorf("Conv: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[float64]:
		w := inputs[1].(*tensor.Dense[float64])
		var b *tensor.Dense[float64]
		if len(inputs) > 2 && inputs[2] != nil {
			b = inputs[2].(*tensor.Dense[float64])
		}
		var (
			out *tensor.Dense[float64]
			err error
		)
		switch x.Shape().NDim() {
		case 3:
			out, err = conv1d(x, w, b, node)
		default:
			out, err = conv2d(x, w, b, node)
		}
		if err != nil {
			return nil, fmt.Errorf("Conv: %w", err)
		}
		return []tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("Conv: unsupported type %T", inputs[0])
	}
}

func opConvTranspose(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	// 校验 auto_pad/output_shape 并预处理 pads（独立实现见 convtranspose_validate.go）。
	prepared, err := prepareConvTransposeNode(node, inputs)
	if err != nil {
		return nil, err
	}
	node = prepared
	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		w := inputs[1].(*tensor.Dense[float32])
		var b *tensor.Dense[float32]
		if len(inputs) > 2 && inputs[2] != nil {
			b = inputs[2].(*tensor.Dense[float32])
		}
		out, err := convTranspose(x, w, b, node)
		if err != nil {
			return nil, fmt.Errorf("ConvTranspose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	case *tensor.Dense[float64]:
		w := inputs[1].(*tensor.Dense[float64])
		var b *tensor.Dense[float64]
		if len(inputs) > 2 && inputs[2] != nil {
			b = inputs[2].(*tensor.Dense[float64])
		}
		out, err := convTranspose(x, w, b, node)
		if err != nil {
			return nil, fmt.Errorf("ConvTranspose: %w", err)
		}
		return []tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("ConvTranspose: unsupported type %T", inputs[0])
	}
}

func conv1d[T tensor.Numeric](x, w *tensor.Dense[T], b *tensor.Dense[T], node *ir.Node) (*tensor.Dense[T], error) {
	xShape := x.Shape() // [N, C, L]
	wShape := w.Shape() // [OC, IC/group, K]
	if xShape.NDim() != 3 || wShape.NDim() != 3 {
		return nil, fmt.Errorf("conv1d requires 3D input and weight, got %v and %v", xShape, wShape)
	}

	N, C, L := xShape[0], xShape[1], xShape[2]
	OC, K := wShape[0], wShape[2]
	group := int(node.GetAttrInt("group", 1))
	icPerGroup := C / group
	ocPerGroup := OC / group

	strides := node.GetAttrInts("strides", []int64{1})
	dilations := node.GetAttrInts("dilations", []int64{1})
	stride := int(strides[0])
	dilation := int(dilations[0])
	effK := (K-1)*dilation + 1

	pads := normalizePads(node.GetAttrInts("pads", nil), 1)
	padLeft, padRight := int(pads[0]), int(pads[1])
	outL := (L+padLeft+padRight-effK)/stride + 1

	outShape := tensor.Shape{N, OC, outL}
	xData, wData := x.Data(), w.Data()
	// conv 的 GEMM/小形状路径可能依赖输出零初始化（VAD decoder OC=1/outL=1
	// 的回归验证过）；这里使用零初始化的池缓冲，避免池复用时读到旧数据。
	outData, pooledOut := allocData[T](outShape.Size(), true)
	var biasData []T
	if b != nil {
		biasData = b.Data()
	}

	// float32 快速路径：im2col/等价布局 + 现有 GEMM 内核（convGemmF32 系列）。
	// 非 float32 或形状/属性不满足条件时返回 false，继续走下面的标量循环。
	// activeConvConfig 的 UseSIMD / UseTiledGEMM / UseParallelConv 均在
	// convGemmF32* / gemmF32Auto 中生效；UseSIMD=false 时回退标量 GEMM。
	if xf, ok := any(xData).([]float32); ok {
		wf := any(wData).([]float32)
		var bf []float32
		if biasData != nil {
			bf = any(biasData).([]float32)
		}
		of := any(outData).([]float32)
		if conv1dF32Fast(xf, wf, bf, of,
			N, C, L, OC, K, group, icPerGroup, ocPerGroup,
			stride, dilation, padLeft, padRight, outL) {
			return wrapDense[T](outShape, outData, pooledOut), nil
		}
	}

	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			for oc := 0; oc < ocPerGroup; oc++ {
				absOC := g*ocPerGroup + oc
				for outPos := 0; outPos < outL; outPos++ {
					sum := T(0)
					if biasData != nil {
						sum = biasData[absOC]
					}
					for ic := 0; ic < icPerGroup; ic++ {
						absIC := g*icPerGroup + ic
						for k := 0; k < K; k++ {
							inPos := outPos*stride - padLeft + k*dilation
							if inPos < 0 || inPos >= L {
								continue
							}
							xIdx := (n*C+absIC)*L + inPos
							wIdx := ((absOC*icPerGroup+ic)*K + k)
							sum += xData[xIdx] * wData[wIdx]
						}
					}
					outData[(n*OC+absOC)*outL+outPos] = sum
				}
			}
		}
	}

	return wrapDense[T](outShape, outData, pooledOut), nil
}

// conv1dFusedTapEnabled 控制 SIMD 构建下 stride=1、group=1 dense conv1d 是否
// 使用“tap 融合”微内核：每个 C 输出块只 load/store 一次，在该块内按
// (ic, k) 顺序累加所有 kernel tap（权重无需重排，直接按 [OC][C][K] 读取）。
// 默认 true；关闭后回退到原有 im2col col + gemmF32 路径（测试/对照用）。
var conv1dFusedTapEnabled = true

// conv1dK1TapEnabled 控制 1x1/pad=0/group=1 的 SIMD conv1d 是否使用 K=1 tap
// 融合路径（默认 true）；关闭后回退到原 1x1 直通 GEMM 路径（A/B/测试用）。
var conv1dK1TapEnabled = true

// conv1dTap5RowsEnabled 控制 tap 融合路径是否使用 5 行分组/微内核（5x16/5x8/5x4）；
// 关闭后使用 4 行分组（4x16/4x8/4x4）做 A/B；N150 可临时切换该变量。
var conv1dTap5RowsEnabled = true

// conv1dK1FastKernelEnabled 控制 1x1 层是否使用无内层 k 循环的专用 K=1 内核
// （默认 true）；false 时回退通用 tap K=1 内核（A/B 用）。
var conv1dK1FastKernelEnabled = true

// conv1dTapNarrowTailsEnabled 控制 tap 融合路径对 outL 尾列的列宽：true 时
// 补齐到 4 的倍数并用 4 列 128-bit（Float32x4）尾内核（4x4/2x4/1x4），
// false 时补齐到 8 的倍数（4x8/2x8/1x8）。默认 false：本机实测窄尾慢约 4%
// （256-bit 广播增加抵消了 FMA uop 节省）；N150 可在构建前临时置 true 做 A/B。
var conv1dTapNarrowTailsEnabled = false

// conv1dParallelMinWork 是 conv1d 快速路径启用多 worker 的最小估算工作量
// (ocPerGroup*outL*colSize)；默认 500k。调低可让较小层并行，但会增加
// goroutine 启动/futex 开销，需按层大小与主机实测。
var conv1dParallelMinWork = 500_000

// conv1dF32Fast 用 im2col + float32 GEMM 计算 1-D 卷积（输入 [N,C,L]，
// 权重 [OC, IC/group, K]，输出 [N,OC,outL]）。支持 stride、dilation、
// 正向/负向（裁剪）pad、group 与 bias；返回 false 表示不适用，由调用方
// 走通用标量路径。
//
// 每次 (n,g) 只构建 [icPerGroup*K, outL] 的 col 矩阵并通过 scratch 池复用；
// 1x1/stride=1/无 pad 时输入本身就是 col 布局，直接做 GEMM，不复制。
// 并行化按输出通道 M 行分块（由 conv1dGemmF32 完成），GEMM 的分块、SIMD 与
// 列并行策略复用 convGemmF32 / convGemmF32WithBias。
func conv1dF32Fast(
	xData, wData, biasData, outData []float32,
	N, C, L, OC, K, group, icPerGroup, ocPerGroup,
	stride, dilation, padLeft, padRight, outL int,
) bool {
	if outL <= 0 || N < 0 || C < 0 || OC < 0 || icPerGroup <= 0 || ocPerGroup <= 0 ||
		K <= 0 || group <= 0 || stride <= 0 || dilation <= 0 {
		return false
	}
	if group*icPerGroup != C || group*ocPerGroup != OC {
		return false
	}
	colSize := icPerGroup * K
	if OC*colSize > len(wData) || N*C*L > len(xData) || N*OC*outL > len(outData) {
		return false
	}
	if biasData != nil && len(biasData) < OC {
		return false
	}

	kc := activeConvConfig

	// 深度（group == C、icPerGroup == 1）1-D 卷积走直接逐通道内核：
	// 避免 im2col 与每通道 M=1 的小 GEMM 开销。MeloTTS 的 12 个 group=192 Conv1d
	// 走此路径；UseDepthwiseKernel=false 时回退到下面的 im2col + GEMM 通用路径。
	if group > 1 && icPerGroup == 1 && L > 0 && (kc == nil || kc.UseDepthwiseKernel) {
		workers := 1
		if N*OC*outL*K > 250_000 && (kc == nil || kc.UseParallelConv) {
			cfg := kc
			if cfg == nil {
				cfg = DefaultKernelConfig()
			}
			workers = cfg.Workers()
		}
		depthwiseConv1dF32(xData, wData, biasData, outData,
			N, C, L, OC, K, ocPerGroup, stride, dilation, padLeft, outL, workers)
		return true
	}

	// 并行阈值与 conv2d 的 float32 im2col 路径一致；总工作量按每个 (n,g) 估算，
	// 实际 worker 数还受 ocPerGroup 行数限制。
	maxWorkers := 1
	work := ocPerGroup * outL * colSize
	if work > conv1dParallelMinWork && (kc == nil || kc.UseParallelConv) {
		cfg := kc
		if cfg == nil {
			cfg = DefaultKernelConfig()
		}
		maxWorkers = cfg.Workers()
	}

	// 1x1、stride=1、无 pad、outL==L、group=1：SIMD 时直接走 tap 融合内核
	// （K=1），输入切片本身是 [C,L]，无需 im2col/B panel/权重重排；L%8!=0 时
	// 仅在 scratch 中补零到 8 列。group!=1 仍走下面的通用 GEMM。
	if conv1dFusedTapEnabled && conv1dK1TapEnabled &&
		K == 1 && stride == 1 && padLeft == 0 && padRight == 0 &&
		outL == L && group == 1 && kc != nil && kc.SIMDEnabled() && kc.TiledGEMMEnabled() {
		if conv1dF32K1TapGemm(xData, wData, biasData, outData,
			N, C, L, OC, maxWorkers) {
			return true
		}
	}

	// 1x1、stride=1、无 pad、outL==L：每个 (n,g) 的输入切片本身就是
	// [icPerGroup, L] 的 col 矩阵，直接作为 GEMM 的 B，避免复制。
	if K == 1 && stride == 1 && padLeft == 0 && padRight == 0 && outL == L {
		for n := 0; n < N; n++ {
			for g := 0; g < group; g++ {
				xSlice := xData[n*C*L+g*icPerGroup*L : n*C*L+(g+1)*icPerGroup*L]
				wSlice := wData[g*ocPerGroup*colSize : (g+1)*ocPerGroup*colSize]
				oOff := (n*OC + g*ocPerGroup) * outL
				oSlice := outData[oOff : oOff+ocPerGroup*outL]
				var bSlice []float32
				if biasData != nil {
					bSlice = biasData[g*ocPerGroup : (g+1)*ocPerGroup]
				}
				conv1dGemmF32(wSlice, xSlice, oSlice, bSlice, ocPerGroup, outL, colSize, maxWorkers)
			}
		}
		return true
	}

	// SIMD + tiled、stride=1、group=1 的 dense conv（TTS 的 237 个 dense
	// Conv1d 全部满足）：只构造一次零 padding 输入 xp，不再构建 im2col col 或
	// packed B 面板。分两种内核：
	// tap 融合微内核（C 输出块只 load/store 一次，权重保持原始 [OC][C][K]
	// 布局直接读取；4x16/4x8/1x16/1x8 覆盖所有列/行）；outL%8!=0 时在
	// worker 私有 scratch 上把列数补齐到 8 的倍数，再复制前 outL 列。
	// 关闭 conv1dFusedTapEnabled 则回退到下面的 col + gemmF32 既有路径。
	// 非 SIMD 构建、UseSIMD=false、UseTiledGEMM=false、stride!=1、group!=1
	// 均保持下面的 col + gemmF32 既有路径。
	if conv1dFusedTapEnabled &&
		kc != nil && kc.SIMDEnabled() && kc.TiledGEMMEnabled() &&
		stride == 1 && group == 1 {
		if conv1dF32FusedTapGemm(xData, wData, biasData, outData,
			N, C, L, OC, K, dilation, padLeft, outL, maxWorkers) {
			return true
		}
		return false
	}
	// 一般情况：每个 (n,g) 构建一次 [colSize, outL] 的 col 矩阵。
	col := getFloat32Scratch(colSize * outL)
	defer putFloat32Scratch(col)
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			im2col1dF32(xData, col, n, g, C, L, icPerGroup, K, outL, stride, dilation, padLeft)
			wSlice := wData[g*ocPerGroup*colSize : (g+1)*ocPerGroup*colSize]
			oOff := (n*OC + g*ocPerGroup) * outL
			oSlice := outData[oOff : oOff+ocPerGroup*outL]
			var bSlice []float32
			if biasData != nil {
				bSlice = biasData[g*ocPerGroup : (g+1)*ocPerGroup]
			}
			conv1dGemmF32(wSlice, col, oSlice, bSlice, ocPerGroup, outL, colSize, maxWorkers)
		}
	}
	return true
}

// im2col1dF32 为 1-D 卷积构建 col 矩阵 [icPerGroup*K, outL]（float32）。
// 行顺序为 ic*K+k，与权重 [OC, icPerGroup, K] 的行内布局一致。
// 对每个 (ic,k) 预计算合法输出区间 [lo,hi)：区间外填 0，区间内按 stride
// 读取 x；负 pad 时 lo 可能大于 0（跳过左侧裁剪），pad 使窗口越界时补 0。
func im2col1dF32(
	xData, col []float32,
	n, g, C, L, icPerGroup, K, outL, stride, dilation, padLeft int,
) {
	base := n*C*L + g*icPerGroup*L
	row := 0
	for ic := 0; ic < icPerGroup; ic++ {
		xRow := xData[base+ic*L : base+(ic+1)*L]
		for k := 0; k < K; k++ {
			off := k*dilation - padLeft // inPos = outPos*stride + off
			lo := 0
			if off < 0 {
				lo = (-off + stride - 1) / stride
			}
			if lo > outL {
				lo = outL
			}
			hi := 0
			if off <= L-1 {
				hi = (L-1-off)/stride + 1
				if hi > outL {
					hi = outL
				}
			}
			if hi < lo {
				hi = lo
			}
			dst := col[row*outL : (row+1)*outL]
			clear(dst[:lo])
			// 注意：窗口整体在输入之外时 lo 可能被 clamp 到 outL（lo==hi），
			// 此时 lo+off 可能为负；必须跳过 copy，否则空区间也会因负下标 panic。
			if lo < hi {
				if stride == 1 {
					src := lo + off
					copy(dst[lo:hi], xRow[src:src+(hi-lo)])
				} else {
					src := lo*stride + off
					for p := lo; p < hi; p++ {
						dst[p] = xRow[src]
						src += stride
					}
				}
			}
			clear(dst[hi:])
			row++
		}
	}
}

// depthwiseConv1dF32 计算 1-D depthwise 卷积（group == C、icPerGroup == 1，
// 允许 ocPerGroup = OC/group >= 1）。输入 [N,C,L]，权重 [C, OC/group, K]，
// 输出 [N,OC,outL]。对输出通道 oc，输入通道 g = oc/ocPerGroup，权重行恰好
// 是 w[oc*K:(oc+1)*K]（与 Conv 权重布局一致），因此无需重排权重；
// 每个 (n,oc) 平面写输出互不相交，按 N*OC 并行。支持 stride、dilation、
// 正负 pad 与 bias；内部区域用无边界检查的 K 次采样，边界区域做范围判断。
func depthwiseConv1dF32(
	xf, wf, bf, of []float32,
	N, C, L, OC, K, ocPerGroup, stride, dilation, padLeft, outL, maxWorkers int,
) {
	forEachIndexParallel(N*OC, maxWorkers, func(plane int) {
		n := plane / OC
		oc := plane % OC
		g := oc / ocPerGroup
		xRow := xf[(n*C+g)*L : (n*C+g+1)*L]
		wRow := wf[oc*K : (oc+1)*K]
		outRow := of[(n*OC+oc)*outL : (n*OC+oc+1)*outL]
		bv := float32(0)
		if bf != nil {
			bv = bf[oc]
		}

		// 内部区域 [pLo,pHi)：所有 K 个采样点都在 [0,L) 内。
		pLo := 0
		if padLeft > 0 {
			pLo = (padLeft + stride - 1) / stride
		}
		if pLo > outL {
			pLo = outL
		}
		pHi := 0
		if rhs := L - 1 + padLeft - (K-1)*dilation; rhs >= 0 {
			pHi = rhs/stride + 1
			if pHi > outL {
				pHi = outL
			}
		}
		if pHi < pLo {
			pHi = pLo
		}

		if K == 3 {
			w0, w1, w2 := wRow[0], wRow[1], wRow[2]
			d := dilation
			for p := pLo; p < pHi; p++ {
				base := p*stride - padLeft
				outRow[p] = bv + xRow[base]*w0 + xRow[base+d]*w1 + xRow[base+2*d]*w2
			}
		} else {
			for p := pLo; p < pHi; p++ {
				base := p*stride - padLeft
				sum := bv
				for k := 0; k < K; k++ {
					sum += xRow[base+k*dilation] * wRow[k]
				}
				outRow[p] = sum
			}
		}
		// 边界区域 [0,pLo) 与 [pHi,outL)；pHi >= pLo，两段不重叠。
		for p := 0; p < pLo; p++ {
			base := p*stride - padLeft
			sum := bv
			for k := 0; k < K; k++ {
				inPos := base + k*dilation
				if inPos >= 0 && inPos < L {
					sum += xRow[inPos] * wRow[k]
				}
			}
			outRow[p] = sum
		}
		for p := pHi; p < outL; p++ {
			base := p*stride - padLeft
			sum := bv
			for k := 0; k < K; k++ {
				inPos := base + k*dilation
				if inPos >= 0 && inPos < L {
					sum += xRow[inPos] * wRow[k]
				}
			}
			outRow[p] = sum
		}
	})
}

// conv1dGemmF32 计算 C[M,N] = W[M,K] * B[K,N]（bias 非 nil 时再逐行加 bias）。
// M 为输出通道组大小；大 M 按 4 行对齐分块并行，每个 worker 写 C 的独立行区间。
// 实际 GEMM 走 convGemmF32 / convGemmF32WithBias，因此 UseSIMD、UseTiledGEMM
// 与 GOMAXPROCS/UseParallelConv 的策略与 conv2d 保持一致。
func conv1dGemmF32(W, B, C, bias []float32, M, N, K, maxWorkers int) {
	if M <= 0 || N <= 0 || K <= 0 {
		return
	}
	if maxWorkers <= 1 || M < 8 {
		if bias != nil {
			convGemmF32WithBias(W, B, C, M, N, K, bias)
		} else {
			convGemmF32(W, B, C, M, N, K)
		}
		return
	}
	nWorkers := min(maxWorkers, (M+3)/4)
	chunk := ((M+nWorkers-1)/nWorkers + 3) &^ 3
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		start := w * chunk
		if start >= M {
			break
		}
		end := min(start+chunk, M)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			if bias != nil {
				convGemmF32WithBias(W[start*K:], B, C[start*N:], end-start, N, K, bias[start:])
			} else {
				convGemmF32(W[start*K:], B, C[start*N:], end-start, N, K)
			}
		}(start, end)
	}
	wg.Wait()
}

func conv2d[T tensor.Numeric](x, w *tensor.Dense[T], b *tensor.Dense[T], node *ir.Node) (*tensor.Dense[T], error) {
	xShape := x.Shape() // [N, C, H, W]
	wShape := w.Shape() // [OC, IC/group, KH, KW]

	if xShape.NDim() != 4 || wShape.NDim() != 4 {
		return nil, fmt.Errorf("conv2d requires 4D input and weight, got %v and %v", xShape, wShape)
	}

	N := xShape[0]
	C := xShape[1]
	H := xShape[2]
	W := xShape[3]
	OC := wShape[0]
	KH := wShape[2]
	KW := wShape[3]

	group := int(node.GetAttrInt("group", 1))
	icPerGroup := C / group
	ocPerGroup := OC / group

	strides := node.GetAttrInts("strides", []int64{1, 1})
	strideH, strideW := int(strides[0]), int(strides[1])

	dilations := node.GetAttrInts("dilations", []int64{1, 1})
	dilH, dilW := int(dilations[0]), int(dilations[1])

	effKH := (KH-1)*dilH + 1
	effKW := (KW-1)*dilW + 1

	// Fast path: depthwise float32 conv (group==C>1, icPerGroup==1, no dilation)
	kc := activeConvConfig
	useDepthwise := kc == nil || kc.UseDepthwiseKernel
	if useDepthwise && group > 1 && group == C && icPerGroup == 1 && dilH == 1 && dilW == 1 {
		if xf, ok := any(x.Data()).([]float32); ok {
			wf := any(w.Data()).([]float32)
			padTop, padLeft, padBottom, padRight := computePads(node, H, W, KH, KW, strideH, strideW)
			OH := (H+padTop+padBottom-KH)/strideH + 1
			OW := (W+padLeft+padRight-KW)/strideW + 1
			outShape := tensor.Shape{N, OC, OH, OW}
			var bf []float32
			if b != nil {
				bf = any(b.Data()).([]float32)
			}
			dwWorkers := 1
			if N*C*OH*OW*KH*KW > 250_000 && (kc == nil || kc.UseParallelConv) {
				cfg := kc
				if cfg == nil {
					cfg = DefaultKernelConfig()
				}
				dwWorkers = cfg.Workers()
			}
			out := depthwiseF32(xf, wf, bf, N, C, H, W, KH, KW, OH, OW,
				strideH, strideW, padTop, padLeft, dwWorkers)
			return any(tensor.NewDense[float32](outShape, out)).(*tensor.Dense[T]), nil
		}
	}

	padTop, padLeft, padBottom, padRight := computePads(node, H, W, effKH, effKW, strideH, strideW)

	OH := (H+padTop+padBottom-effKH)/strideH + 1
	OW := (W+padLeft+padRight-effKW)/strideW + 1

	// Fast path: 1x1 conv, stride 1, no padding, group 1, float32
	use1x1 := kc == nil || kc.Use1x1FastPath
	if use1x1 && KH == 1 && KW == 1 && strideH == 1 && strideW == 1 &&
		padTop == 0 && padLeft == 0 && padBottom == 0 && padRight == 0 &&
		group == 1 && dilH == 1 && dilW == 1 {
		if xf, ok := any(x.Data()).([]float32); ok {
			wf := any(w.Data()).([]float32)
			outShape := tensor.Shape{N, OC, H, W}
			HW := H * W
			outData := make([]float32, N*OC*HW)
			for n := 0; n < N; n++ {
				// X[n] is [C, H*W], W is [OC, C] — GEMM: W × X[n] → out[n]
				xSlice := xf[n*C*HW : (n+1)*C*HW]
				oSlice := outData[n*OC*HW : (n+1)*OC*HW]
				work := OC * HW * C
				if work > 500_000 && (kc == nil || kc.UseParallelConv) {
					cfg := kc
					if cfg == nil {
						cfg = DefaultKernelConfig()
					}
					// OC(行)が小さいと行分割では worker 数が頭打ちになるため、
					// 行分割で worker を飽和できず、かつ列ストライプ数の方が多い場合のみ
					// 列(HW)方向に分割する(行分割で足りる形状は行分割の方が速い)
					colStripes := (HW + nc - 1) / nc
					preferCol := OC/4 < cfg.Workers() && colStripes > OC/4
					// B(入力)がキャッシュを大きく超え A(重み)が L2 に収まる形状では、
					// 行分割だと worker ごとに B 全体を読み直すため列分割が有利
					if !preferCol && C*HW*4 > 8<<20 && OC*C*4 <= 2<<20 && colStripes >= cfg.Workers() {
						preferCol = true
					}
					if preferCol {
						convGemmF32ParallelCols(wf, xSlice, oSlice, OC, HW, C, cfg.Workers())
					} else if OC >= 16 {
						nWorkers := min(cfg.Workers(), OC)
						chunk := ((OC+nWorkers-1)/nWorkers + 3) &^ 3
						var wg sync.WaitGroup
						for worker := 0; worker < nWorkers; worker++ {
							start := worker * chunk
							end := min(start+chunk, OC)
							if start >= end {
								break
							}
							wg.Add(1)
							go func(start, end int) {
								defer wg.Done()
								convGemmF32(wf[start*C:end*C], xSlice, oSlice[start*HW:end*HW], end-start, HW, C)
							}(start, end)
						}
						wg.Wait()
					} else {
						convGemmF32(wf, xSlice, oSlice, OC, HW, C)
					}
				} else {
					convGemmF32(wf, xSlice, oSlice, OC, HW, C)
				}
			}
			if b != nil {
				bf := any(b.Data()).([]float32)
				for n := 0; n < N; n++ {
					oBase := n * OC * HW
					for oc := 0; oc < OC; oc++ {
						bv := bf[oc]
						off := oBase + oc*HW
						oSlice := outData[off : off+HW : off+HW] // BCE
						for i := 0; i < HW; i++ {
							oSlice[i] += bv
						}
					}
				}
			}
			// Note: activation is applied by opFusedConv, not here
			return any(tensor.NewDense[float32](outShape, outData)).(*tensor.Dense[T]), nil
		}
	}

	// Fast path: Winograd F(2x2,3x3) — 3x3 s1 の dense conv を FLOP 1/2.25 で計算
	if winogradApplicable(kc, group, KH, KW, strideH, strideW, dilH, dilW, C, OC, OH, OW) {
		if xf, ok := any(x.Data()).([]float32); ok {
			wf := any(w.Data()).([]float32)
			var bf []float32
			if b != nil {
				bf = any(b.Data()).([]float32)
			}
			outShape := tensor.Shape{N, OC, OH, OW}
			out := make([]float32, outShape.Size())
			wgWorkers := 1
			if OC*OH*OW*C > 500_000 && (kc == nil || kc.UseParallelConv) {
				cfg := kc
				if cfg == nil {
					cfg = DefaultKernelConfig()
				}
				wgWorkers = cfg.Workers()
			}
			convWinogradF32(xf, wf, bf, out, N, C, H, W, OC, OH, OW, padTop, padLeft, wgWorkers)
			return any(tensor.NewDense[float32](outShape, out)).(*tensor.Dense[T]), nil
		}
	}

	outShape := tensor.Shape{N, OC, OH, OW}
	outData := make([]T, outShape.Size())
	xData := x.Data()
	wData := w.Data()

	// im2col + GEMM approach with optional goroutine parallelism.
	colSize := icPerGroup * KH * KW
	patchSize := OH * OW

	// Parallelism threshold: only when GEMM is large enough to amortize overhead
	gemmWork := ocPerGroup * patchSize * colSize
	maxWorkers := 1
	if gemmWork > 500_000 && (kc == nil || kc.UseParallelConv) {
		cfg := kc
		if cfg == nil {
			cfg = DefaultKernelConfig()
		}
		maxWorkers = cfg.Workers()
	}

	xf, xIsF32 := any(xData).([]float32)
	wf, wIsF32 := any(wData).([]float32)
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			wOff := g * ocPerGroup * colSize
			oOff := n*OC*patchSize + g*ocPerGroup*patchSize

			if xIsF32 && wIsF32 {
				var bias []float32
				if b != nil {
					bias = any(b.Data()).([]float32)[g*ocPerGroup : (g+1)*ocPerGroup]
				}
				convIm2colGemmStripsF32(
					xf, wf[wOff:wOff+ocPerGroup*colSize], bias,
					any(outData).([]float32)[oOff:oOff+ocPerGroup*patchSize],
					n, g, C, H, W, icPerGroup, ocPerGroup,
					KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW,
					maxWorkers)
				continue
			}

			// 汎用フォールバック(float32 以外)
			col := make([]T, colSize*patchSize)
			im2col(xData, col, n, g, C, H, W, icPerGroup,
				KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW, 0, OH)
			gemmNN(wData[wOff:], col, outData[oOff:], ocPerGroup, patchSize, colSize)
			if b != nil {
				addBiasGroup(outData[oOff:], b.Data()[g*ocPerGroup:], ocPerGroup, patchSize)
			}
		}
	}

	return tensor.NewDense[T](outShape, outData), nil
}

// convStripTargetFloats は 1 ストリップの col バッファの目標要素数(≈768KB)。
// col を L2 キャッシュ内に保つことで im2col 結果の RAM 往復を避ける。
// テストから縮小してストリップ分割を強制できるよう変数にしている。
var convStripTargetFloats = 192 * 1024

// convIm2colGemmStripsF32 は im2col + GEMM を出力行ストリップ単位で融合実行する。
// col 行列全体(数十 MB になり得る)を作らず、L2 に収まるストリップごとに
// im2col → GEMM → bias 付きコピーを行い、ストリップを worker に動的分配する。
func convIm2colGemmStripsF32(
	xf, wf, bias, of []float32,
	n, g, C, H, W, icPerGroup, ocPerGroup int,
	KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW int,
	maxWorkers int,
) {
	colSize := icPerGroup * KH * KW
	patchSize := OH * OW

	// ストリップ行数: A(重み)の再読込を抑えるため 1 ストリップ ≥ nc 列を確保しつつ、
	// col ストリップが L2 に収まる範囲に抑える
	minRows := (nc + OW - 1) / OW
	l2Rows := convStripTargetFloats / (colSize * OW)
	stripRows := max(minRows, l2Rows)
	// worker より十分多くのストリップを作り端数を平準化(下限は minRows)
	if maxWorkers > 1 {
		if perW := (OH + maxWorkers - 1) / maxWorkers; stripRows > perW {
			stripRows = max(minRows, perW)
		}
	}
	stripRows = min(stripRows, OH)

	nStrips := (OH + stripRows - 1) / stripRows

	// ストリップ数で十分な並列度が得られない場合(深い層の小空間 conv 等)は、
	// col 全体を作って OC(行)方向に分割する従来方式の方が速い
	if nStrips < maxWorkers && ocPerGroup/4 > nStrips {
		col := getFloat32Scratch(colSize * patchSize)
		im2col(xf, col, n, g, C, H, W, icPerGroup,
			KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW, 0, OH)
		nWorkers := min(maxWorkers, ocPerGroup/4)
		chunk := ((ocPerGroup+nWorkers-1)/nWorkers + 3) &^ 3
		var wg sync.WaitGroup
		for w := 0; w < nWorkers; w++ {
			ocStart := w * chunk
			if ocStart >= ocPerGroup {
				break
			}
			ocEnd := min(ocStart+chunk, ocPerGroup)
			wg.Add(1)
			go func(ocStart, ocEnd int) {
				defer wg.Done()
				if bias != nil {
					convGemmF32WithBias(wf[ocStart*colSize:], col, of[ocStart*patchSize:],
						ocEnd-ocStart, patchSize, colSize, bias[ocStart:])
				} else {
					convGemmF32(wf[ocStart*colSize:], col, of[ocStart*patchSize:],
						ocEnd-ocStart, patchSize, colSize)
				}
			}(ocStart, ocEnd)
		}
		wg.Wait()
		putFloat32Scratch(col)
		return
	}

	// 単一ストリップなら中間バッファを介さず出力へ直接 GEMM(bias 融合)
	if nStrips <= 1 {
		col := getFloat32Scratch(colSize * patchSize)
		im2col(xf, col, n, g, C, H, W, icPerGroup,
			KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW, 0, OH)
		if bias != nil {
			convGemmF32WithBias(wf, col, of, ocPerGroup, patchSize, colSize, bias)
		} else {
			convGemmF32(wf, col, of, ocPerGroup, patchSize, colSize)
		}
		putFloat32Scratch(col)
		return
	}
	runStrip := func(ohFrom, ohTo int) {
		stripPatch := (ohTo - ohFrom) * OW
		col := getFloat32Scratch(colSize * stripPatch)
		im2col(xf, col, n, g, C, H, W, icPerGroup,
			KH, KW, OH, OW, strideH, strideW, padTop, padLeft, dilH, dilW, ohFrom, ohTo)
		cbuf := getFloat32Scratch(ocPerGroup * stripPatch)
		clear(cbuf)
		convGemmF32(wf, col, cbuf, ocPerGroup, stripPatch, colSize)
		// C ストリップを出力の該当列範囲へ行コピー(bias 同時適用)
		dstBase := ohFrom * OW
		for oc := 0; oc < ocPerGroup; oc++ {
			src := cbuf[oc*stripPatch : (oc+1)*stripPatch]
			dst := of[oc*patchSize+dstBase : oc*patchSize+dstBase+stripPatch]
			if bias != nil {
				bv := bias[oc]
				for i, v := range src {
					dst[i] = v + bv
				}
			} else {
				copy(dst, src)
			}
		}
		putFloat32Scratch(cbuf)
		putFloat32Scratch(col)
	}

	nWorkers := min(maxWorkers, nStrips)
	if nWorkers <= 1 {
		for s := 0; s < nStrips; s++ {
			ohFrom := s * stripRows
			runStrip(ohFrom, min(ohFrom+stripRows, OH))
		}
		return
	}
	// 動的分配: P/E コア混在でも遅い worker がボトルネックにならない
	var nextStrip atomic.Int32
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				s := int(nextStrip.Add(1)) - 1
				if s >= nStrips {
					return
				}
				ohFrom := s * stripRows
				runStrip(ohFrom, min(ohFrom+stripRows, OH))
			}
		}()
	}
	wg.Wait()
}

// convTranspose 根据输入张量维度选择 1-D 或 2-D 转置卷积实现。
// 目前的模型（MeloTTS 的 VITS 解码器）使用 1-D 转置卷积做波形上采样。
func convTranspose[T tensor.Numeric](x, w *tensor.Dense[T], b *tensor.Dense[T], node *ir.Node) (*tensor.Dense[T], error) {
	switch {
	case x.Shape().NDim() == 3 && w.Shape().NDim() == 3:
		return convTranspose1d(x, w, b, node)
	case x.Shape().NDim() == 4 && w.Shape().NDim() == 4:
		return convTranspose2d(x, w, b, node)
	default:
		return nil, fmt.Errorf("requires matching 3D (1-D conv) or 4D (2-D conv) input and weight, got %v and %v", x.Shape(), w.Shape())
	}
}

// convTranspose1d 实现 ONNX ConvTranspose 的一维版本。
// 输入布局 [N, C, L]，权重布局 [C, OC/group, K]，输出布局 [N, OC, outL]。
func convTranspose1d[T tensor.Numeric](x, w *tensor.Dense[T], b *tensor.Dense[T], node *ir.Node) (*tensor.Dense[T], error) {
	xShape := x.Shape() // [N, C, L]
	wShape := w.Shape() // [C, OC/group, K]
	if xShape.NDim() != 3 || wShape.NDim() != 3 {
		return nil, fmt.Errorf("convTranspose1d requires 3D input and weight, got %v and %v", xShape, wShape)
	}
	N, C, L := xShape[0], xShape[1], xShape[2]
	if wShape[0] != C {
		return nil, fmt.Errorf("convTranspose1d channel mismatch: input %d vs weight %d", C, wShape[0])
	}
	group := int(node.GetAttrInt("group", 1))
	if group <= 0 || C%group != 0 {
		return nil, fmt.Errorf("convTranspose1d invalid group %d for %d input channels", group, C)
	}
	icPerGroup := C / group
	ocPerGroup := wShape[1]
	OC := ocPerGroup * group
	K := wShape[2]
	if K <= 0 || L < 0 {
		return nil, fmt.Errorf("convTranspose1d invalid input shape %v or kernel shape %v", xShape, wShape)
	}

	strides := node.GetAttrInts("strides", []int64{1})
	stride := int(strides[0])
	dilations := node.GetAttrInts("dilations", []int64{1})
	dilation := int(dilations[0])
	if stride <= 0 || dilation <= 0 {
		return nil, fmt.Errorf("convTranspose1d requires positive stride and dilation")
	}
	pads := normalizePads(node.GetAttrInts("pads", nil), 1)
	padLeft, padRight := int(pads[0]), int(pads[1])
	outPads := normalizePads(node.GetAttrInts("output_padding", nil), 1)
	outPad := int(outPads[0])
	outL := stride*(L-1) + outPad + (K-1)*dilation + 1 - padLeft - padRight
	if outShapeAttr := node.GetAttrInts("output_shape", nil); len(outShapeAttr) == 1 {
		outL = int(outShapeAttr[0])
	}
	if outL < 0 {
		return nil, fmt.Errorf("convTranspose1d computed negative output length %d", outL)
	}

	outShape := tensor.Shape{N, OC, outL}
	outData := make([]T, outShape.Size())
	xData, wData := x.Data(), w.Data()
	var biasData []T
	if b != nil {
		biasData = b.Data()
		if len(biasData) != OC {
			return nil, fmt.Errorf("convTranspose1d bias length %d does not match output channels %d", len(biasData), OC)
		}
	}

	// float32 快速路径：GEMM(W^T, X) + col2im 散射，复用 convGemmF32* 与
	// SIMD/并行策略；UseConvTransposeGEMM=false 时保持原有标量散射实现。
	useConvTrGEMM := activeConvConfig == nil || activeConvConfig.UseConvTransposeGEMM
	if useConvTrGEMM {
		if xf, ok := any(xData).([]float32); ok {
			wf := any(wData).([]float32)
			of := any(outData).([]float32)
			var bf []float32
			if biasData != nil {
				bf = any(biasData).([]float32)
			}
			if convTranspose1dF32GEMM(xf, wf, bf, of,
				N, C, L, OC, K, group, icPerGroup, ocPerGroup,
				stride, dilation, padLeft, outL) {
				return any(tensor.NewDense[float32](outShape, of)).(*tensor.Dense[T]), nil
			}
		}
	}

	// 直接散射实现：先按通道填充 bias，再把每个输入位置乘权重累加到输出。
	for n := 0; n < N; n++ {
		for oc := 0; oc < OC; oc++ {
			base := (n*OC + oc) * outL
			if biasData != nil {
				for p := 0; p < outL; p++ {
					outData[base+p] = biasData[oc]
				}
			}
		}
	}
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			for ocLocal := 0; ocLocal < ocPerGroup; ocLocal++ {
				oc := g*ocPerGroup + ocLocal
				for icLocal := 0; icLocal < icPerGroup; icLocal++ {
					ic := g*icPerGroup + icLocal
					for inPos := 0; inPos < L; inPos++ {
						xv := xData[(n*C+ic)*L+inPos]
						for k := 0; k < K; k++ {
							outPos := inPos*stride - padLeft + k*dilation
							if outPos < 0 || outPos >= outL {
								continue
							}
							outData[(n*OC+oc)*outL+outPos] += xv * wData[(ic*ocPerGroup+ocLocal)*K+k]
						}
					}
				}
			}
		}
	}

	return tensor.NewDense[T](outShape, outData), nil
}

// convTranspose1dF32GEMM 用 GEMM + col2im 计算 float32 1-D 转置卷积。
// 输入 [N,C,L]，权重 [C, OC/group, K]，输出 [N,OC,outL]。
//
// 每个 (n,g) 先把本组权重重排为 WT[ocLocal*K+k, icLocal]，然后
// GEMM: WT [ocPerGroup*K, icPerGroup] × X_g [icPerGroup, L] → col [ocPerGroup*K, L]，
// 再按 outPos = inPos*stride - padLeft + k*dilation 把 col 行散射累加到输出。
// 这样 GEMM 的 FLOPs 与朴素散射相同（不会像按输出位置 gather 那样在
// stride>1 时因补零放大 stride 倍），并复用 convGemmF32* 的 tiled/SIMD/
// 行并行实现。output_padding / output_shape 只影响 outL，由越界判断自然裁剪；
// 支持正负 pad、dilation、group 与 bias；返回 false 时调用方走标量循环。
func convTranspose1dF32GEMM(
	xf, wf, bias, of []float32,
	N, C, L, OC, K, group, icPerGroup, ocPerGroup,
	stride, dilation, padLeft, outL int,
) bool {
	if N < 0 || C <= 0 || L <= 0 || OC <= 0 || K <= 0 || group <= 0 ||
		icPerGroup <= 0 || ocPerGroup <= 0 || stride <= 0 || dilation <= 0 || outL <= 0 {
		return false
	}
	if group*icPerGroup != C || group*ocPerGroup != OC {
		return false
	}
	if C*ocPerGroup*K > len(wf) || N*C*L > len(xf) || N*OC*outL > len(of) {
		return false
	}
	if bias != nil && len(bias) < OC {
		return false
	}

	kc := activeConvConfig
	maxWorkers := 1
	work := N * OC * K * L * icPerGroup
	if work > 500_000 && (kc == nil || kc.UseParallelConv) {
		cfg := kc
		if cfg == nil {
			cfg = DefaultKernelConfig()
		}
		maxWorkers = cfg.Workers()
	}

	// 复用 scratch：wt 每个 group 打包一次（N 个 batch 复用），col 每个
	// (n,g) clear 后复用；都不在循环内重新分配。
	wt := getFloat32Scratch(ocPerGroup * K * icPerGroup)
	col := getFloat32Scratch(ocPerGroup * K * L)
	defer putFloat32Scratch(wt)
	defer putFloat32Scratch(col)

	for g := 0; g < group; g++ {
		// 权重 w[ic, ocLocal, k] → WT[(ocLocal*K+k), ic]。
		for icLocal := 0; icLocal < icPerGroup; icLocal++ {
			srcBase := (g*icPerGroup + icLocal) * ocPerGroup * K
			for ocLocal := 0; ocLocal < ocPerGroup; ocLocal++ {
				for k := 0; k < K; k++ {
					wt[(ocLocal*K+k)*icPerGroup+icLocal] = wf[srcBase+ocLocal*K+k]
				}
			}
		}
		for n := 0; n < N; n++ {
			xSlice := xf[n*C*L+g*icPerGroup*L : n*C*L+(g+1)*icPerGroup*L]
			clear(col)
			conv1dGemmF32(wt, xSlice, col, nil, ocPerGroup*K, L, icPerGroup, maxWorkers)
			oOff := (n*OC + g*ocPerGroup) * outL
			oSlice := of[oOff : oOff+ocPerGroup*outL]
			col2im1dAddF32(col, oSlice, ocPerGroup, K, L, outL, stride, dilation, padLeft, maxWorkers)
		}
	}
	if bias != nil {
		forEachIndexParallel(N*OC, maxWorkers, func(row int) {
			bv := bias[row%OC]
			dst := of[row*outL : (row+1)*outL]
			for i := range dst {
				dst[i] += bv
			}
		})
	}
	return true
}

// col2im1dAddF32 把 col [ocPerGroup*K, L] 按 1-D 转置卷积的几何关系
// 散射累加到输出 of [ocPerGroup, outL]（仅追加，不初始化）。同一 oc 的
// 不同 k/inPos 可能落到同一 outPos，因此对 outPos 做 +=；不同 oc 输出
// 行互不相交，可按 oc 并行。
func col2im1dAddF32(
	col, of []float32,
	ocPerGroup, K, L, outL, stride, dilation, padLeft, maxWorkers int,
) {
	forEachIndexParallel(ocPerGroup, maxWorkers, func(oc int) {
		outRow := of[oc*outL : (oc+1)*outL]
		for k := 0; k < K; k++ {
			off := k*dilation - padLeft // outPos = inPos*stride + off
			if off > outL-1 {
				continue
			}
			inLo := 0
			if off < 0 {
				inLo = (-off + stride - 1) / stride
			}
			if inLo > L-1 {
				continue
			}
			inHi := L - 1
			if h := (outL - 1 - off) / stride; h < inHi {
				inHi = h
			}
			if inLo > inHi {
				continue
			}
			colRow := col[(oc*K+k)*L : (oc*K+k+1)*L]
			if stride == 1 {
				dst := outRow[off+inLo : off+inHi+1]
				src := colRow[inLo : inHi+1]
				for i, v := range src {
					dst[i] += v
				}
			} else {
				for p := inLo; p <= inHi; p++ {
					outRow[p*stride+off] += colRow[p]
				}
			}
		}
	})
}

func convTranspose2d[T tensor.Numeric](x, w *tensor.Dense[T], b *tensor.Dense[T], node *ir.Node) (*tensor.Dense[T], error) {
	xShape := x.Shape() // [N, C, H, W]
	wShape := w.Shape() // [C, OC/group, KH, KW]
	if xShape.NDim() != 4 || wShape.NDim() != 4 {
		return nil, fmt.Errorf("convTranspose2d requires 4D input and weight, got %v and %v", xShape, wShape)
	}

	N, C, H, W := xShape[0], xShape[1], xShape[2], xShape[3]
	if wShape[0] != C {
		return nil, fmt.Errorf("convTranspose2d channel mismatch: input %d vs weight %d", C, wShape[0])
	}
	group := int(node.GetAttrInt("group", 1))
	icPerGroup := C / group
	ocPerGroup := wShape[1]
	OC := ocPerGroup * group
	KH, KW := wShape[2], wShape[3]

	strides := node.GetAttrInts("strides", []int64{1, 1})
	strideH, strideW := int(strides[0]), int(strides[1])

	dilations := node.GetAttrInts("dilations", []int64{1, 1})
	dilH, dilW := int(dilations[0]), int(dilations[1])
	effKH := (KH-1)*dilH + 1
	effKW := (KW-1)*dilW + 1

	pads := normalizePads(node.GetAttrInts("pads", nil), 2)
	padTop, padLeft, padBottom, padRight := int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])

	outPads := normalizePads(node.GetAttrInts("output_padding", nil), 2)
	outPadH, outPadW := int(outPads[0]), int(outPads[1])

	OH := strideH*(H-1) + outPadH + effKH - padTop - padBottom
	OW := strideW*(W-1) + outPadW + effKW - padLeft - padRight

	if outShapeAttr := node.GetAttrInts("output_shape", nil); len(outShapeAttr) == 2 {
		OH, OW = int(outShapeAttr[0]), int(outShapeAttr[1])
	}

	outShape := tensor.Shape{N, OC, OH, OW}
	outData := make([]T, outShape.Size())
	xData := x.Data()
	wData := w.Data()

	// Fast path: float32, GEMM-based ConvTranspose
	// ConvTranspose = GEMM(W^T, X_col) + col2im
	// W is [IC, OC/g, KH, KW] → reshape to [IC, OC/g*KH*KW]
	// W^T is [OC/g*KH*KW, IC]
	// For each spatial position (ih, iw): output = W^T × x_vec → scatter to output
	useConvTrGEMM := activeConvConfig == nil || activeConvConfig.UseConvTransposeGEMM
	if useConvTrGEMM {
		if xf, ok := any(xData).([]float32); ok && group == 1 {
			wf := any(wData).([]float32)
			of := any(outData).([]float32)
			colSize := OC * KH * KW // = ocPerGroup * KH * KW since group=1

			// Precompute W transposed: W[IC, OC*KH*KW] → WT[OC*KH*KW, IC]
			wt := make([]float32, colSize*C)
			for ic := 0; ic < C; ic++ {
				for ock := 0; ock < colSize; ock++ {
					wt[ock*C+ic] = wf[ic*colSize+ock]
				}
			}

			HW := H * W
			// GEMM(列分割)と col2im(oc 分割)を並列化する
			ctWorkers := 1
			if colSize*HW*C > 500_000 && (activeConvConfig == nil || activeConvConfig.UseParallelConv) {
				ctWorkers = activeConvConfig.Workers()
			}
			for n := 0; n < N; n++ {
				// GEMM: WT[colSize, C] × X[C, H*W] → col[colSize, H*W]
				xOff := n * C * HW
				col := getFloat32Scratch(colSize * HW)
				clear(col)
				convGemmF32ParallelCols(wt, xf[xOff:xOff+C*HW], col, colSize, HW, C, ctWorkers)

				// col2im: scatter col[OC*KH*KW, H*W] → output[OC, OH, OW]
				// oc ごとに出力先が互いに素なため oc 単位で並列化できる
				oOff := n * OC * OH * OW
				forEachIndexParallel(OC, ctWorkers, func(oc int) {
					for kh := 0; kh < KH; kh++ {
						oh0 := -padTop + kh*dilH
						for kw := 0; kw < KW; kw++ {
							ci := (oc*KH+kh)*KW + kw
							colRow := col[ci*HW : (ci+1)*HW]
							ow0 := -padLeft + kw*dilW
							for ih := 0; ih < H; ih++ {
								oh := ih*strideH + oh0
								if oh < 0 || oh >= OH {
									continue
								}
								outRow := oOff + (oc*OH+oh)*OW
								base := ih * W
								for iw := 0; iw < W; iw++ {
									ow := iw*strideW + ow0
									if ow < 0 || ow >= OW {
										continue
									}
									of[outRow+ow] += colRow[base+iw]
								}
							}
						}
					}
				})
				putFloat32Scratch(col)
			}
			goto addBias
		}
	} // end useConvTrGEMM

	// Generic fallback: 7-nested loop
	for n := 0; n < N; n++ {
		for g := 0; g < group; g++ {
			for ic := 0; ic < icPerGroup; ic++ {
				absIC := g*icPerGroup + ic
				for ih := 0; ih < H; ih++ {
					for iw := 0; iw < W; iw++ {
						xv := xData[((n*C+absIC)*H+ih)*W+iw]
						if xv == 0 {
							continue
						}
						for oc := 0; oc < ocPerGroup; oc++ {
							absOC := g*ocPerGroup + oc
							for kh := 0; kh < KH; kh++ {
								oh := ih*strideH - padTop + kh*dilH
								if oh < 0 || oh >= OH {
									continue
								}
								for kw := 0; kw < KW; kw++ {
									ow := iw*strideW - padLeft + kw*dilW
									if ow < 0 || ow >= OW {
										continue
									}
									wIdx := (((absIC*ocPerGroup+oc)*KH + kh) * KW) + kw
									outIdx := ((n*OC+absOC)*OH+oh)*OW + ow
									outData[outIdx] += xv * wData[wIdx]
								}
							}
						}
					}
				}
			}
		}
	}

addBias:

	if b != nil {
		bias := b.Data()
		for n := 0; n < N; n++ {
			for oc := 0; oc < OC; oc++ {
				bv := bias[oc]
				base := (n*OC + oc) * OH * OW
				hw := OH * OW
				oSlice := outData[base : base+hw : base+hw] // BCE
				for i := 0; i < hw; i++ {
					oSlice[i] += bv
				}
			}
		}
	}

	return tensor.NewDense[T](outShape, outData), nil
}

// addBiasGroup adds bias[oc] to each spatial position in out[oc, patchSize].
func addBiasGroup[T tensor.Numeric](out []T, bias []T, ocPerGroup, patchSize int) {
	for oc := 0; oc < ocPerGroup; oc++ {
		bv := bias[oc]
		off := oc * patchSize
		oSlice := out[off : off+patchSize : off+patchSize] // BCE
		for i := 0; i < patchSize; i++ {
			oSlice[i] += bv
		}
	}
}

// im2col extracts image patches into a column matrix.
// 出力行の範囲 [ohFrom, ohTo) のみを書き出す(ストリップ実行用)。
// col layout: [icPerGroup*KH*KW, (ohTo-ohFrom)*OW]
func im2col[T tensor.Numeric](
	xData []T, col []T,
	n, g, C, H, W, icPerGroup, KH, KW, OH, OW,
	strideH, strideW, padTop, padLeft, dilH, dilW, ohFrom, ohTo int,
) {
	HW := H * W
	stripPatch := (ohTo - ohFrom) * OW

	// Fast path: 1x1 kernel, stride 1, no padding → just copy input rows
	if KH == 1 && KW == 1 && strideH == 1 && strideW == 1 &&
		padTop == 0 && padLeft == 0 && OH == H && OW == W {
		for ic := 0; ic < icPerGroup; ic++ {
			absIC := g*icPerGroup + ic
			src := n*C*HW + absIC*HW + ohFrom*W
			copy(col[ic*stripPatch:(ic+1)*stripPatch], xData[src:src+stripPatch])
		}
		return
	}

	// Fast path: no padding → skip bounds checks on ih/iw
	// Verify OH/OW match no-padding case to avoid asymmetric padding issues
	noPadOH := (H-KH)/strideH + 1
	noPadOW := (W-KW)/strideW + 1
	if padTop == 0 && padLeft == 0 && dilH == 1 && dilW == 1 && OH == noPadOH && OW == noPadOW {
		colIdx := 0
		for ic := 0; ic < icPerGroup; ic++ {
			absIC := g*icPerGroup + ic
			xBase := n*C*HW + absIC*HW
			for kh := 0; kh < KH; kh++ {
				for kw := 0; kw < KW; kw++ {
					for oh := ohFrom; oh < ohTo; oh++ {
						ih := oh*strideH + kh
						rowBase := xBase + ih*W
						for ow := 0; ow < OW; ow++ {
							col[colIdx] = xData[rowBase+ow*strideW+kw]
							colIdx++
						}
					}
				}
			}
		}
		return
	}

	// General path with padding/dilation
	// kw ごとに水平方向の有効範囲 [owLo, owHi) を事前計算し、
	// 内側は境界チェックなし(stride 1 なら行 copy)で書き出す
	owLos := make([]int, KW)
	owHis := make([]int, KW)
	for kw := 0; kw < KW; kw++ {
		off := kw*dilW - padLeft // iw = ow*strideW + off
		lo := 0
		if off < 0 {
			lo = (-off + strideW - 1) / strideW
		}
		hi := 0
		if off <= W-1 {
			hi = min(OW, (W-1-off)/strideW+1)
		}
		if hi < lo {
			hi = lo
		}
		owLos[kw], owHis[kw] = lo, hi
	}

	colIdx := 0
	for ic := 0; ic < icPerGroup; ic++ {
		absIC := g*icPerGroup + ic
		xBase := n*C*HW + absIC*HW
		for kh := 0; kh < KH; kh++ {
			for kw := 0; kw < KW; kw++ {
				off := kw*dilW - padLeft
				owLo, owHi := owLos[kw], owHis[kw]
				for oh := ohFrom; oh < ohTo; oh++ {
					ih := oh*strideH - padTop + kh*dilH
					if ih < 0 || ih >= H {
						zeroFill(col[colIdx : colIdx+OW])
						colIdx += OW
						continue
					}
					rowBase := xBase + ih*W
					zeroFill(col[colIdx : colIdx+owLo])
					colIdx += owLo
					if strideW == 1 {
						src := rowBase + owLo + off
						copy(col[colIdx:colIdx+owHi-owLo], xData[src:src+owHi-owLo])
						colIdx += owHi - owLo
					} else {
						src := rowBase + owLo*strideW + off
						for ow := owLo; ow < owHi; ow++ {
							col[colIdx] = xData[src]
							colIdx++
							src += strideW
						}
					}
					zeroFill(col[colIdx : colIdx+OW-owHi])
					colIdx += OW - owHi
				}
			}
		}
	}
}

// zeroFill は s を 0 クリアする(scratch バッファは前回の値が残っているため必須)。
func zeroFill[T tensor.Numeric](s []T) {
	clear(s)
}

// gemmNN computes C += A * B where A is [M,K], B is [K,N], C is [M,N].
// Dispatches to float32-specialized kernel when possible.
func gemmNN[T tensor.Numeric](A, B, C []T, M, N, K int) {
	if N <= 0 || K <= 0 || M <= 0 {
		return
	}
	if maxM := len(C) / N; M > maxM {
		M = maxM
	}
	if maxM := len(A) / K; M > maxM {
		M = maxM
	}
	if maxK := len(B) / N; K > maxK {
		K = maxK
	}

	// Float32 fast path with unrolled inner loops.
	// Keep thin-M cases on the generic path; some encoder shapes hit edge cases
	// in the tiled microkernel and correctness matters more than peak speed there.
	if af, ok := any(A).([]float32); ok && M >= 16 && len(A) >= M*K && len(B) >= K*N && len(C) >= M*N {
		bf := any(B).([]float32)
		cf := any(C).([]float32)
		convGemmF32(af, bf, cf, M, N, K)
		return
	}
	if M*K+K*N > 32*1024 {
		gemmTiledGeneric(A, B, C, M, N, K)
		return
	}
	for i := 0; i < M; i++ {
		cRow := C[i*N : i*N+N : i*N+N] // BCE
		aBase := i * K
		for k := 0; k < K; k++ {
			aik := A[aBase+k]
			if aik == 0 {
				continue
			}
			bRow := B[k*N : k*N+N : k*N+N] // BCE
			for j := 0; j < N; j++ {
				cRow[j] += aik * bRow[j]
			}
		}
	}
}

func gemmTiledGeneric[T tensor.Numeric](A, B, C []T, M, N, K int) {
	const tM = 32
	const tN = 128
	const tK = 64

	for i0 := 0; i0 < M; i0 += tM {
		iEnd := min(i0+tM, M)
		for k0 := 0; k0 < K; k0 += tK {
			kEnd := min(k0+tK, K)
			for j0 := 0; j0 < N; j0 += tN {
				jEnd := min(j0+tN, N)
				jLen := jEnd - j0
				for i := i0; i < iEnd; i++ {
					cRow := C[i*N+j0 : i*N+jEnd : i*N+jEnd] // BCE
					aBase := i * K
					for k := k0; k < kEnd; k++ {
						aik := A[aBase+k]
						if aik == 0 {
							continue
						}
						bRow := B[k*N+j0 : k*N+jEnd : k*N+jEnd] // BCE
						for j := 0; j < jLen; j++ {
							cRow[j] += aik * bRow[j]
						}
					}
				}
			}
		}
	}
}
