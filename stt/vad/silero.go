// 本文件实现 Silero VAD v5（16 kHz 版本）的纯 Go ONNX 推理。
//
// 模型接口（与 sherpa-onnx `silero-vad-model.cc` 的 RunV5 对齐）：
//   - input  float32 [1, 576]：前 64 个样本是上一块的尾部（overlap/context），后 512 个是新样本
//   - state  float32 [2, 1, 128]：LSTM 隐状态（初始全 0），每次用输出的 stateN 替换
//   - sr     int64   [1]：16000（模型内部用 Equal(sr, 16000) 选择 16k 子图）
//   - output float32 [1, 1]：该 32 ms 窗口的语音概率
//   - stateN float32 [2, 1, 128]
//
// 注意：该 ONNX 文件顶层只有 Constant/Equal/If 三个节点，真正算子在 If 的两个子图里
// （Conv/Pad/Gemm/Split/Sigmoid/Tanh/...），且内部会对 576 样本做 reflect pad 64；
// 若只喂 512 样本、不维护 64 样本 overlap，则 16k 子图概率几乎恒低（已实测），必须按
// 上面的 576 样本 + 64 overlap 协议调用。本包已用 ORT 1.32 对照验证逐帧概率一致。
package vad

import (
	"fmt"
	"math"
	"os"

	"github.com/Kazuhito00/onnx-purego-interpreter/onnx"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

const (
	// FrameSamples 是 Silero VAD v5 在 16 kHz 下每次推进的新样本数（512 = 32 ms）。
	FrameSamples = 512
	// overlapSamples 是 Silero VAD v5 在 16 kHz 下需要带入的上一块尾部样本数。
	overlapSamples = 64
	// sileroInputSamples = overlapSamples + FrameSamples = 576。
	sileroInputSamples = overlapSamples + FrameSamples
	// sileroStateSize = 2 * 1 * 128。
	sileroStateSize = 2 * 1 * 128
)

// sileroVAD 是加载好的 Silero VAD v5 模型。非并发安全，由 Segmenter 的互斥锁保护。
type sileroVAD struct {
	sess *onnx.Session
}

// newSileroVAD 从 ONNX 文件加载 Silero VAD v5（16 kHz）模型。
func newSileroVAD(path string) (*sileroVAD, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("vad: read Silero VAD model %q: %w", path, err)
	}
	sess, err := onnx.NewSessionWithOptions(raw)
	if err != nil {
		return nil, fmt.Errorf("vad: load Silero VAD model %q: %w", path, err)
	}
	// 校验输入名集合：必须是 v5 的 input/state/sr；v4 的 input/sr/h/c 不在此实现。
	want := map[string]bool{"input": true, "state": true, "sr": true}
	names := sess.InputNames()
	if len(names) != len(want) {
		return nil, fmt.Errorf("vad: Silero model %q has %d inputs (%v), want 3 (input/state/sr, v5)", path, len(names), names)
	}
	for _, n := range names {
		if !want[n] {
			return nil, fmt.Errorf("vad: Silero model %q has unexpected input %q (want v5 input/state/sr; got %v)", path, n, names)
		}
	}
	return &sileroVAD{sess: sess}, nil
}

// step 用持久 state/context 计算一个 512 样本帧的语音概率，并就地更新状态。
// 供流式 VAD 使用；frame 必须恰好 512 个样本，context/state 长度分别为 64/256。
func (m *sileroVAD) step(frame []float32, state, context []float32) (float32, error) {
	if m == nil || m.sess == nil {
		return 0, fmt.Errorf("vad: nil Silero session")
	}
	if len(frame) != FrameSamples || len(context) != overlapSamples || len(state) != sileroStateSize {
		return 0, fmt.Errorf("vad: invalid stream step sizes frame=%d context=%d state=%d", len(frame), len(context), len(state))
	}
	input := make([]float32, sileroInputSamples)
	copy(input[:overlapSamples], context)
	copy(input[overlapSamples:], frame)
	copy(context, input[sileroInputSamples-overlapSamples:])
	x := tensor.NewDense[float32](tensor.Shape{1, sileroInputSamples}, input)
	st := tensor.NewDense[float32](tensor.Shape{2, 1, 128}, state)
	sr := tensor.NewDenseScalar[int64](SampleRate)
	outs, err := m.sess.RunWithNames(onnx.Inputs("input", x, "state", st, "sr", sr))
	if err != nil {
		return 0, fmt.Errorf("vad: Silero stream inference failed: %w", err)
	}
	out, ok := outs["output"].(*tensor.Dense[float32])
	if !ok || out.Len() < 1 {
		return 0, fmt.Errorf("vad: Silero stream output invalid type=%T", outs["output"])
	}
	p := out.Data()[0]
	if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) {
		return 0, fmt.Errorf("vad: Silero stream produced non-finite probability")
	}
	stateN, ok := outs["stateN"].(*tensor.Dense[float32])
	if !ok || len(stateN.Data()) != sileroStateSize {
		return 0, fmt.Errorf("vad: Silero stream stateN invalid")
	}
	copy(state, stateN.Data())
	return p, nil
}

// probs 计算每 32 ms 帧的语音概率。len(probs) = ceil(len(wave)/512)。
// wave 为 16 kHz 单声道 float32（约 [-1,1]）；最后一帧不足 512 的部分补零。
// 每次调用都从全零 state 与全零 context 开始（即独立流）；模型调用串行由调用方保证。
func (m *sileroVAD) probs(wave []float32) ([]float32, error) {
	if m == nil || m.sess == nil {
		return nil, fmt.Errorf("vad: nil Silero session")
	}
	n := len(wave)
	if n == 0 {
		return nil, nil
	}
	nFrames := (n + FrameSamples - 1) / FrameSamples
	probs := make([]float32, nFrames)
	state := make([]float32, sileroStateSize)
	context := make([]float32, overlapSamples)
	input := make([]float32, sileroInputSamples)
	// 标量 int64（shape []），不要改成 [1]（见文件头注释）。
	sr := tensor.NewDenseScalar[int64](SampleRate)

	for k := 0; k < nFrames; k++ {
		// 组装 [context(64) | 当前 512 样本（不足补零）]。
		copy(input[:overlapSamples], context)
		start := k * FrameSamples
		end := start + FrameSamples
		if end > n {
			end = n
		}
		for i := range input[overlapSamples:] {
			input[overlapSamples+i] = 0
		}
		copy(input[overlapSamples:], wave[start:end])
		// 下一帧的 context = 当前 576 输入的最后 64 个样本（即当前 512 样本的尾部 64）。
		copy(context, input[sileroInputSamples-overlapSamples:])

		x := tensor.NewDense[float32](tensor.Shape{1, sileroInputSamples}, input)
		st := tensor.NewDense[float32](tensor.Shape{2, 1, 128}, state)
		outs, err := m.sess.RunWithNames(onnx.Inputs("input", x, "state", st, "sr", sr))
		if err != nil {
			return nil, fmt.Errorf("vad: Silero inference failed at frame %d: %w", k, err)
		}
		out, ok := outs["output"].(*tensor.Dense[float32])
		if !ok {
			return nil, fmt.Errorf("vad: Silero output %q has unexpected type %T", "output", outs["output"])
		}
		if out.Len() < 1 {
			return nil, fmt.Errorf("vad: Silero output is empty")
		}
		p := out.Data()[0]
		if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) {
			return nil, fmt.Errorf("vad: Silero produced non-finite probability at frame %d", k)
		}
		probs[k] = p

		stateN, ok := outs["stateN"].(*tensor.Dense[float32])
		if !ok {
			return nil, fmt.Errorf("vad: Silero stateN has unexpected type %T", outs["stateN"])
		}
		if len(stateN.Data()) != sileroStateSize {
			return nil, fmt.Errorf("vad: Silero stateN has %d elements, want %d", len(stateN.Data()), sileroStateSize)
		}
		// 复制 stateN（输出可能引用 Session 复用 arena，必须在下次 Run 前拷出）。
		copy(state, stateN.Data())
	}
	return probs, nil
}
