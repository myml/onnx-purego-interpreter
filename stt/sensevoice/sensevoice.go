// Package sensevoice 提供 SenseVoice（iic/SenseVoiceSmall ONNX 导出）的纯 Go 推理封装：
// 16 kHz 单声道 PCM -> Kaldi 风格 80 维 fbank -> LFR(7,6) -> CMVN -> ONNX 推理 ->
// CTC 贪心解码 -> 文本与语言/情绪/事件等元数据。
//
// 支持的模型文件为 sherpa-onnx 官方 asr-models 中的
// sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17（fp32 或 int8），以及同结构的
// SenseVoice ONNX 导出。不依赖 CGO、Python、SentencePiece 或任何第三方 Go 库。
//
// 典型用法：
//
//	r, err := sensevoice.New("/opt/asr-go/models/sensevoice",
//	    sensevoice.Options{Model: "auto", Language: "auto"})
//	if err != nil { ... }
//	res, err := r.Transcribe(pcm16k) // pcm16k: []float32，16 kHz 单声道，范围约 [-1,1]
//	fmt.Println(res.Text, res.Language)
//
// ITN（标点/数字规范化）与语言可按次覆盖（见 TranscribeOptions），也可在 New 时设默认：
//
//	res, err := r.Transcribe(pcm16k, sensevoice.TranscribeOptions{ITN: true})
//
// 限制与建议：
//   - 输入必须是 16 kHz 单声道 PCM；其它采样率/多声道请在调用前转换（重采样/混音）。
//   - 纯 Go 解释器内存与耗时随音频长度增长很快（42 s 单段达 ~9.7 GB、RTF≈1.1@4 vCPU），
//     生产环境应先用 VAD 切成 ≤10–15 s 的片段再调用（见包内 README/PERF）。
//   - 每个 Recognizer 内部用互斥锁串行化 ONNX Session 调用（Session 非并发安全）；
//     并发调用是安全的，但会排队执行。多个并发 worker 请各自创建 Recognizer（内存×N）。
//   - 当前接口不接收 context，也没有最大时长限制（后续可扩展）；调用方可自行控制分段/超时。
package sensevoice

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/onnx"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 说明：为了避免把函数注释写在 package 之前的 doc.go 之外，这里保留包级文档；
// 具体 API 的说明见各类型/函数注释。

// 预定义错误。调用方可用 errors.Is 判断。
var (
	// ErrModelNotFound 表示模型文件不存在，或 Model 选择值无法解析。
	ErrModelNotFound = errors.New("sensevoice: model file not found")
	// ErrUnsupportedModel 表示 ONNX 模型结构/元数据不是本包支持的 SenseVoice 导出。
	ErrUnsupportedModel = errors.New("sensevoice: unsupported model")
	// ErrEmptyAudio 表示输入 PCM 长度为 0。
	ErrEmptyAudio = errors.New("sensevoice: empty audio")
	// ErrAudioTooShort 表示输入不足 25 ms（16 kHz 下 400 个样本），无法形成任何 fbank 帧。
	ErrAudioTooShort = errors.New("sensevoice: audio too short; need at least 25 ms (400 samples at 16 kHz mono)")
	// ErrInvalidPCM 表示输入包含 NaN 或 Inf。
	ErrInvalidPCM = errors.New("sensevoice: invalid PCM sample (NaN or Inf)")
	// ErrInvalidLanguage 表示 language 取值不在 auto/zh/en/yue/ja/ko 内。
	ErrInvalidLanguage = errors.New("sensevoice: invalid language")
)

// Options 配置 Recognizer 的加载与默认推理行为。零值可用。
type Options struct {
	// Model 选择模型格式："auto"（默认，优先 fp32，其次 int8）、"fp32"、"int8"，
	// 或一个 .onnx 文件路径（相对路径基于 modelDir）。fp32 与当前 FunASR 输出更接近；
	// int8 内存更小但可能有可观测的精度退化（例如英文 "gold" -> "code"）。
	Model string

	// Language 是默认语种提示，取值 "auto"（默认）、"zh"、"en"、"yue"、"ja"、"ko"。
	// 空字符串等价于 "auto"。强烈建议保持 "auto"：实验表明强制错误语种可能使输出退化。
	Language string

	// ITN 是默认是否启用标点/数字 ITN，默认 false（与 N150 现网 FunASR 服务一致，无标点）。
	// true 对应 ONNX 输入 text_norm=14（withitn），模型会输出标点并把数字/英文规范化；
	// false 对应 text_norm=15（woitn）。
	ITN bool

	// Threads 限制 ONNX 解释器的并行 goroutine 数；0 表示使用解释器默认值
	// （runtime.GOMAXPROCS）。>0 时通过 onnx.WithKernelConfig 的 MaxThreads 生效。
	Threads int

	// TokensFile 覆盖 tokens.txt 路径；空字符串表示 <modelDir>/tokens.txt。
	TokensFile string
}

// Recognizer 是加载好的 SenseVoice 识别器。并发安全：内部用互斥锁串行化 Session 调用。
// 加载后不可变，可被多个 goroutine 复用；无需显式 Close。
type Recognizer struct {
	modelPath   string
	modelFormat string
	tokensPath  string
	meta        *senseVoiceMeta
	tokens      []string

	defaultLanguage string
	defaultITN      bool

	mu   sync.Mutex
	sess *onnx.Session
}

// Result 是一次识别的结果。
type Result struct {
	// Text 是识别文本：已去掉开头 4 个 query field（语言/情绪/事件/text_norm），
	// 已完成 SentencePiece 的 "▁" -> 空格转换，并删除正文中残留的 <|...|> 特殊标签，
	// 首尾空白已去除。中文/日文通常无空格，英文/韩文词间空格来自 "▁"。
	Text string

	// Language 是模型检测到的语言标签（去掉 <|...|> 后的形式），如 "zh"、"en"、"yue"、
	// "ja"、"ko"；模型未给出时可空。注意：这不是请求里传入的 language hint。
	Language string
	// Emotion 是模型输出的首个情绪标签（如 "NEUTRAL"、"HAPPY"、"ANGRY"）；未知可空。
	Emotion string
	// Event 是模型输出的首个事件标签（如 "Speech"、"Laughter"）；未知可空。
	Event string

	// ITN 是本次识别实际使用的 ITN 开关（true=withitn/text_norm=14）。
	ITN bool

	// Tokens 是正文（前 4 个 query field 之后）的 token 字符串序列（"▁" 已替换为空格）。
	// 其中可能包含被 Text 删除的事件/情绪标签（如 "<|Laughter|>"），便于调试。
	Tokens []string
	// Timestamps 是与 Tokens 对应的 CTC 帧起始时间（秒），基于 LFR 帧移
	// 10ms*lfr_window_shift（SenseVoice 为 0.06 s），已减去 4 个 query 帧。
	// 这是 CTC 贪心解码的时间戳，精度约为一个 LFR 帧（60 ms），不是强制对齐结果。
	Timestamps []float64
}

// TranscribeOptions 是对单次 Transcribe/TranscribeInt16 调用的覆盖选项。
//
// 语义（按次传入时）：
//   - Language 为空表示沿用 Recognizer 的默认语种；否则必须是 auto/zh/en/yue/ja/ko 之一。
//   - ITN 字段在传入 TranscribeOptions 时总是按字面值生效（零值 false 即关闭）。
//     因此若只想覆盖 Language 又不想改变默认 ITN，请从
//     Recognizer.DefaultTranscribeOptions() 复制后再改字段。
//
// 不传任何 TranscribeOptions 时，使用 Recognizer 的默认语言与默认 ITN。
type TranscribeOptions struct {
	Language string
	ITN      bool
}

// New 加载 modelDir 下的 SenseVoice ONNX 模型、tokens.txt 与 metadata，并创建解释器 Session。
//
// modelDir 需包含 model.onnx 和/或 model.int8.onnx，以及 tokens.txt；Selection 与默认值见
// Options。加载 fp32 模型本机约需 1 s，峰值内存会显著上升（见 README/PERF）；New 结束前
// 会释放模型文件字节并触发一次 GC，以降低常驻内存。
//
// 返回的错误 wrapping ErrModelNotFound / ErrUnsupportedModel / ErrInvalidLanguage 等，
// 可用 errors.Is 判断。
func New(modelDir string, opts Options) (*Recognizer, error) {
	modelDir = strings.TrimSpace(modelDir)
	if modelDir == "" {
		return nil, fmt.Errorf("sensevoice: empty model directory")
	}
	st, err := os.Stat(modelDir)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: model directory %q: %w", modelDir, err)
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("sensevoice: model directory %q is not a directory", modelDir)
	}
	if opts.Threads < 0 {
		return nil, fmt.Errorf("sensevoice: Threads must be >= 0, got %d", opts.Threads)
	}

	langName := canonicalLanguageName(opts.Language)
	if !isAllowedLanguage(langName) {
		return nil, fmt.Errorf("%w: %q (valid: auto, zh, en, yue, ja, ko)", ErrInvalidLanguage, opts.Language)
	}

	modelPath, format, err := resolveModelPath(modelDir, opts.Model)
	if err != nil {
		return nil, err
	}

	mb, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: read model %q: %w", modelPath, err)
	}
	rawMeta, err := parseONNXMetadata(mb)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: parse metadata of %q: %w", modelPath, err)
	}
	meta, err := parseSenseVoiceMeta(rawMeta)
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrUnsupportedModel, modelPath, err)
	}

	tokensPath := opts.TokensFile
	if strings.TrimSpace(tokensPath) == "" {
		tokensPath = filepath.Join(modelDir, "tokens.txt")
	}
	tokens, err := loadTokens(tokensPath, meta.vocabSize)
	if err != nil {
		return nil, err
	}

	if _, ok := meta.langIDs[langName]; !ok {
		return nil, fmt.Errorf("%w: %q has no language id in model metadata", ErrInvalidLanguage, langName)
	}

	var sessionOpts []onnx.SessionOption
	if opts.Threads > 0 {
		kc := onnx.DefaultKernelConfig()
		kc.MaxThreads = opts.Threads
		sessionOpts = append(sessionOpts, onnx.WithKernelConfig(kc))
	}

	sess, err := onnx.NewSessionWithOptions(mb, sessionOpts...)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: load ONNX model %q: %w", modelPath, err)
	}
	if err := validateInputNames(sess.InputNames()); err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrUnsupportedModel, modelPath, err)
	}

	r := &Recognizer{
		modelPath:       modelPath,
		modelFormat:     format,
		tokensPath:      tokensPath,
		meta:            meta,
		tokens:          tokens,
		defaultLanguage: langName,
		defaultITN:      opts.ITN,
		sess:            sess,
	}
	// 释放模型文件字节。onnx.Session 已自行物化初始量；强制一次 GC 避免近 1 GB 的
	// 文件缓冲长时间留在常驻内存（峰值 RSS 不变，但可降低稳态内存）。
	mb = nil
	runtime.GC()

	return r, nil
}

// ModelPath 返回实际加载的 ONNX 模型文件路径。
func (r *Recognizer) ModelPath() string { return r.modelPath }

// ModelFormat 返回实际加载的模型格式："fp32" 或 "int8"。
func (r *Recognizer) ModelFormat() string { return r.modelFormat }

// Metadata 返回 ONNX metadata_props 的副本（keys 如 model_type、vocab_size、with_itn 等）。
func (r *Recognizer) Metadata() map[string]string {
	out := make(map[string]string, len(r.meta.raw))
	for k, v := range r.meta.raw {
		out[k] = v
	}
	return out
}

// DefaultTranscribeOptions 返回 Recognizer 当前的默认单次调用选项（语言与 ITN）。
// 便于在只覆盖某一项时复制后修改，避免意外改变另一项。
func (r *Recognizer) DefaultTranscribeOptions() TranscribeOptions {
	return TranscribeOptions{Language: r.defaultLanguage, ITN: r.defaultITN}
}

// Transcribe 对 16 kHz 单声道 float32 PCM 执行识别。
//
// pcm 应归一化到约 [-1,1]（与 sherpa-onnx 的 normalize_samples=0 行为一致：前端会在
// fbank 前乘 32768；若模型 metadata 指定 normalize_samples=1 则不缩放）。输入长度需
// ≥400 个样本（25 ms）；建议单段 ≤10–15 s，更长音频请先 VAD 切段。
//
// 可传入至多一个（或依次传入）TranscribeOptions 覆盖默认语言/ITN；语义见
// TranscribeOptions。不传时使用 New 时的默认值。
//
// 同一 Recognizer 的调用会串行执行（Session 非并发安全）；并发调用安全但按到达顺序排队。
func (r *Recognizer) Transcribe(pcm []float32, opts ...TranscribeOptions) (Result, error) {
	langName := r.defaultLanguage
	itn := r.defaultITN
	for _, o := range opts {
		if l := normalizeLanguageName(o.Language); l != "" {
			if !isAllowedLanguage(l) {
				return Result{}, fmt.Errorf("%w: %q (valid: auto, zh, en, yue, ja, ko)", ErrInvalidLanguage, o.Language)
			}
			langName = l
		}
		itn = o.ITN
	}
	langID, ok := r.meta.langIDs[langName]
	if !ok {
		return Result{}, fmt.Errorf("%w: %q has no language id in model metadata", ErrInvalidLanguage, langName)
	}
	textNorm := r.meta.withoutITN
	if itn {
		textNorm = r.meta.withITN
	}

	feat, frames, err := r.extractFeatures(pcm)
	if err != nil {
		return Result{}, err
	}
	return r.runFeatures(feat, frames, langID, textNorm, itn)
}

// TranscribeInt16 是 int16 PCM（16 kHz 单声道）的便捷入口。
// 会把样本按 /32768 转成 float32 后走与 Transcribe 相同的路径（与直接传 float32 PCM 等价）。
func (r *Recognizer) TranscribeInt16(pcm []int16, opts ...TranscribeOptions) (Result, error) {
	f := make([]float32, len(pcm))
	for i, v := range pcm {
		f[i] = float32(v) / 32768.0
	}
	return r.Transcribe(f, opts...)
}

// extractFeatures 执行纯 Go 前端：校验 PCM -> 量纲缩放 -> fbank -> LFR -> CMVN。
func (r *Recognizer) extractFeatures(pcm []float32) ([]float32, int, error) {
	if len(pcm) == 0 {
		return nil, 0, ErrEmptyAudio
	}
	if len(pcm) < minAudioSamples {
		return nil, 0, fmt.Errorf("%w: got %d samples, need at least %d", ErrAudioTooShort, len(pcm), minAudioSamples)
	}
	scale := float32(32768.0)
	if r.meta.normalizeSamples {
		scale = 1
	}
	wave := make([]float32, len(pcm))
	for i, v := range pcm {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, 0, fmt.Errorf("%w: sample %d", ErrInvalidPCM, i)
		}
		wave[i] = v * scale
	}

	fbank := defaultFrontend.computeFbank(wave)
	if len(fbank) == 0 {
		return nil, 0, fmt.Errorf("%w: got %d samples", ErrAudioTooShort, len(pcm))
	}
	fbankFrames := len(fbank) / fbankNumMelBins
	feat, frames := applyLFR(fbank, fbankFrames, fbankNumMelBins, r.meta.lfrWindowSize, r.meta.lfrWindowShift)
	if frames <= 0 || len(feat) != frames*r.meta.featDim {
		return nil, 0, fmt.Errorf("sensevoice: internal frontend dimension mismatch (frames=%d len=%d want=%d)", frames, len(feat), frames*r.meta.featDim)
	}
	applyCMVN(feat, r.meta.featDim, r.meta.negMean, r.meta.invStd)
	return feat, frames, nil
}

// runFeatures 把已提取的 [T, featDim] 特征送入 ONNX Session 并解码。
// 调用方可以是 Transcribe（经前端）或测试（直接喂预计算特征）。
// 注意：Session.Run 非并发安全，这里用 r.mu 串行化；解码也在锁内完成，因为输出张量可能
// 引用 Session 内部复用的 arena，必须在下次 Run 前读取/转换完毕。
func (r *Recognizer) runFeatures(feat []float32, frames int, langID, textNorm int32, itn bool) (Result, error) {
	if frames <= 0 {
		return Result{}, fmt.Errorf("%w: no feature frames", ErrAudioTooShort)
	}
	if len(feat) != frames*r.meta.featDim {
		return Result{}, fmt.Errorf("sensevoice: feature length %d does not match %d frames x %d", len(feat), frames, r.meta.featDim)
	}

	x := tensor.NewDense[float32](tensor.Shape{1, frames, r.meta.featDim}, feat)
	xLen := tensor.NewDense[int32](tensor.Shape{1}, []int32{int32(frames)})
	langT := tensor.NewDense[int32](tensor.Shape{1}, []int32{langID})
	textNormT := tensor.NewDense[int32](tensor.Shape{1}, []int32{textNorm})

	r.mu.Lock()
	defer r.mu.Unlock()

	outs, err := r.sess.RunWithNames(onnx.Inputs(
		"x", x,
		"x_length", xLen,
		"language", langT,
		"text_norm", textNormT,
	))
	if err != nil {
		return Result{}, fmt.Errorf("sensevoice: inference failed: %w", err)
	}

	out, ok := outs["logits"]
	if !ok {
		if len(outs) == 1 {
			for _, v := range outs {
				out = v
			}
		} else {
			return Result{}, fmt.Errorf("sensevoice: model has no output named %q (got %d outputs)", "logits", len(outs))
		}
	}
	dense, ok := out.(*tensor.Dense[float32])
	if !ok {
		return Result{}, fmt.Errorf("sensevoice: output logits has unexpected type %T (want float32 tensor)", out)
	}
	shape := dense.Shape()
	if len(shape) != 3 || shape[0] != 1 || shape[2] != r.meta.vocabSize {
		return Result{}, fmt.Errorf("sensevoice: unexpected logits shape %v (want [1, T+4, %d])", shape, r.meta.vocabSize)
	}
	return r.decode(dense.Data(), shape[1], itn)
}

// queryFieldCount 是 SenseVoice 输出中位于文本之前的 query 帧/token 数：
// 依次为 language、emotion、event、text_norm。
const queryFieldCount = 4

// decode 对原始 logits（形状 [outFrames, vocab]）执行 CTC 贪心解码并组装 Result。
//
// 与 sherpa-onnx 的 OfflineCtcGreedySearchDecoder + ConvertSenseVoiceResult 对齐：
//   - 逐帧 argmax；跳过 blank（默认 0）；连续相同 id 只保留一次（遇到 blank 后重新允许）
//   - 前 4 个解码 token 作为 query field 消费（不进入文本）；若不足 4 个则文本为空
//   - 其余 token 按 tokens.txt 查表，U+2581 "▁" 替换为空格；删除残留的 <|...|>
//   - 前 3 个 query token 经 stripAngleTag 得到 Language/Emotion/Event
//   - 时间戳 = (帧号 - 4) * 10ms * lfr_window_shift（SenseVoice 为 0.06 s），下限 0
func (r *Recognizer) decode(data []float32, outFrames int, itn bool) (Result, error) {
	vocab := r.meta.vocabSize
	if outFrames <= 0 {
		return Result{}, fmt.Errorf("sensevoice: empty logits (0 output frames)")
	}
	if len(data) != outFrames*vocab {
		return Result{}, fmt.Errorf("sensevoice: logits length %d does not match %d frames x %d vocab", len(data), outFrames, vocab)
	}

	res := Result{ITN: itn}
	type decodedToken struct {
		id    int
		frame int
	}
	ids := make([]decodedToken, 0, outFrames)
	prev := -1
	blank := int(r.meta.blankID)
	for t := 0; t < outFrames; t++ {
		row := data[t*vocab : (t+1)*vocab]
		best, bestVal := 0, row[0]
		for v := 1; v < vocab; v++ {
			if row[v] > bestVal {
				bestVal = row[v]
				best = v
			}
		}
		if best != blank && best != prev {
			ids = append(ids, decodedToken{id: best, frame: t})
		}
		prev = best
	}

	if len(ids) >= 3 {
		res.Language = stripAngleTag(r.tokens[ids[0].id])
		res.Emotion = stripAngleTag(r.tokens[ids[1].id])
		res.Event = stripAngleTag(r.tokens[ids[2].id])
	}
	if len(ids) <= queryFieldCount {
		return res, nil
	}

	body := ids[queryFieldCount:]
	res.Tokens = make([]string, 0, len(body))
	res.Timestamps = make([]float64, 0, len(body))
	var sb strings.Builder
	frameShift := 0.010 * float64(r.meta.lfrWindowShift) // 10 ms * LFR 步长；SenseVoice=0.06 s
	for _, tok := range body {
		sym := r.tokens[tok.id]
		mapped := strings.ReplaceAll(sym, "\u2581", " ")
		res.Tokens = append(res.Tokens, mapped)
		sec := float64(tok.frame-queryFieldCount) * frameShift
		if sec < 0 {
			sec = 0
		}
		res.Timestamps = append(res.Timestamps, sec)
		sb.WriteString(mapped)
	}
	res.Text = strings.TrimSpace(stripSpecialTags(sb.String()))
	return res, nil
}

// stripAngleTag 把 "<|zh|>" 形式转成 "zh"；非标签原样返回（去首尾空白）。
func stripAngleTag(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 4 && strings.HasPrefix(s, "<|") && strings.HasSuffix(s, "|>") {
		return s[2 : len(s)-2]
	}
	return s
}

// stripSpecialTags 删除文本中的 <|...|> 特殊标签（情绪/事件/语言/文本规范化等）。
// 未闭合的 "<|" 原样保留。与 N150 FunASR 服务的 re.sub(r'<\|[^|]*\|>', ”, text) 行为对齐。
func stripSpecialTags(s string) string {
	if !strings.Contains(s, "<|") {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for len(s) > 0 {
		i := strings.Index(s, "<|")
		if i < 0 {
			b.WriteString(s)
			break
		}
		b.WriteString(s[:i])
		rest := s[i+2:]
		j := strings.Index(rest, "|>")
		if j < 0 {
			b.WriteString(s[i:])
			break
		}
		s = rest[j+2:]
	}
	return b.String()
}

// resolveModelPath 按 Options.Model 解析要加载的 ONNX 文件并返回格式标签。
func resolveModelPath(modelDir, selection string) (path, format string, err error) {
	fp32 := filepath.Join(modelDir, "model.onnx")
	int8 := filepath.Join(modelDir, "model.int8.onnx")
	exists := func(p string) bool {
		st, err := os.Stat(p)
		return err == nil && !st.IsDir()
	}
	switch strings.ToLower(strings.TrimSpace(selection)) {
	case "", "auto":
		if exists(fp32) {
			return fp32, "fp32", nil
		}
		if exists(int8) {
			return int8, "int8", nil
		}
		return "", "", fmt.Errorf("%w: neither %s nor %s exists", ErrModelNotFound, fp32, int8)
	case "fp32", "f32", "float32", "model.onnx":
		if !exists(fp32) {
			return "", "", fmt.Errorf("%w: %s", ErrModelNotFound, fp32)
		}
		return fp32, "fp32", nil
	case "int8", "i8", "quantized", "model.int8.onnx":
		if !exists(int8) {
			return "", "", fmt.Errorf("%w: %s", ErrModelNotFound, int8)
		}
		return int8, "int8", nil
	default:
		p := selection
		if !filepath.IsAbs(p) {
			p = filepath.Join(modelDir, p)
		}
		if !strings.HasSuffix(strings.ToLower(p), ".onnx") {
			return "", "", fmt.Errorf("%w: invalid Model selection %q (use auto/fp32/int8 or a .onnx path)", ErrModelNotFound, selection)
		}
		if !exists(p) {
			return "", "", fmt.Errorf("%w: %s", ErrModelNotFound, p)
		}
		format := "fp32"
		if strings.Contains(strings.ToLower(filepath.Base(p)), "int8") {
			format = "int8"
		}
		return p, format, nil
	}
}

// validateInputNames 校验模型输入恰好是 SenseVoice 预期的 4 个输入。
func validateInputNames(names []string) error {
	want := map[string]bool{"x": true, "x_length": true, "language": true, "text_norm": true}
	for _, n := range names {
		if !want[n] {
			return fmt.Errorf("unexpected input %q (inputs: %v)", n, names)
		}
		delete(want, n)
	}
	if len(want) > 0 {
		missing := make([]string, 0, len(want))
		for n := range want {
			missing = append(missing, n)
		}
		return fmt.Errorf("missing required input(s) %v (inputs: %v)", missing, names)
	}
	return nil
}

// loadTokens 读取 SentencePiece 导出的 tokens.txt（每行：symbol id），按 id 建立查找表。
// 要求 id 覆盖 [0, vocabSize) 且无重复。symbol 可包含空格；id 以最后一个空格分隔。
func loadTokens(path string, vocabSize int) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: read tokens %q: %w", path, err)
	}
	if vocabSize <= 0 {
		return nil, fmt.Errorf("sensevoice: invalid vocab size %d", vocabSize)
	}
	tokens := make([]string, vocabSize)
	seen := make([]bool, vocabSize)
	for lineno, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimRight(raw, "\r")
		if line == "" {
			continue
		}
		i := strings.LastIndexByte(line, ' ')
		if i < 0 {
			return nil, fmt.Errorf("sensevoice: tokens %q line %d: missing id", path, lineno+1)
		}
		sym := line[:i]
		idStr := strings.TrimSpace(line[i+1:])
		id, err := strconv.Atoi(idStr)
		if err != nil {
			return nil, fmt.Errorf("sensevoice: tokens %q line %d: bad id %q: %w", path, lineno+1, idStr, err)
		}
		if id < 0 || id >= vocabSize {
			return nil, fmt.Errorf("sensevoice: tokens %q line %d: id %d out of range [0,%d)", path, lineno+1, id, vocabSize)
		}
		if seen[id] {
			return nil, fmt.Errorf("sensevoice: tokens %q line %d: duplicate id %d", path, lineno+1, id)
		}
		tokens[id] = sym
		seen[id] = true
	}
	for id, ok := range seen {
		if !ok {
			return nil, fmt.Errorf("sensevoice: tokens %q missing id %d (vocab_size=%d)", path, id, vocabSize)
		}
	}
	return tokens, nil
}

// normalizeLanguageName 统一小写/去空白；空字符串保持为空（表示"沿用默认"）。
func normalizeLanguageName(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

// canonicalLanguageName 把空字符串归一为 "auto"。
func canonicalLanguageName(s string) string {
	if n := normalizeLanguageName(s); n != "" {
		return n
	}
	return "auto"
}

// isAllowedLanguage 判断语种名是否为 SenseVoice 查询支持的值。
func isAllowedLanguage(l string) bool {
	switch l {
	case "auto", "zh", "en", "yue", "ja", "ko":
		return true
	default:
		return false
	}
}
