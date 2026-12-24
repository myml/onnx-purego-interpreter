package melotts

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/onnx"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 预定义错误。
var (
	// ErrNoText 表示文本规范化/分词后没有可合成 token（空串、全 OOV 等）。
	ErrNoText = errors.New("melotts: no synthesizable text")
	// ErrInvalidSpeed 表示语速 <=0。
	ErrInvalidSpeed = errors.New("melotts: speed must be > 0")
	// ErrInvalidLengthScale 表示 length_scale <=0。
	ErrInvalidLengthScale = errors.New("melotts: length_scale must be > 0")
	// ErrModelOutput 表示模型输出不符合预期（缺少输出、类型/形状异常等）。
	ErrModelOutput = errors.New("melotts: unexpected model output")
	// ErrNilEmit 表示 SynthesizeStream 的 emit 回调为空。
	ErrNilEmit = errors.New("melotts: nil stream callback")
)

// Chunk 是句级流式合成的一段结果。模型本身按句生成，因此每个 Chunk 对应一句音频；
// Final 表示这是本次输入的最后一句。
type Chunk struct {
	Samples       []float32
	SampleRate    int
	SentenceIndex int
	Final         bool
}

// Result 是整段文本的合成结果。
type Result struct {
	Samples    []float32 // 44.1kHz 单声道波形，已做 ScaleSilence（silence_scale=0.2 默认）
	SampleRate int
	Sentences  []Sentence // 前端分句结果（含 X/XTones，便于测试与调试）
}

// Synthesizer 是加载好的 MeloTTS 合成器。内部 ONNX Session 非并发安全，因此用互斥锁
// 串行化 Synthesize/SynthesizeStream；Frontend.Tokenize 只读、可并发。
type Synthesizer struct {
	fe         *Frontend
	sess       *onnx.Session
	cfg        config
	sampleRate int
	speakerID  int64
	mu         sync.Mutex
}

// New 加载模型目录并创建合成器。默认只加载纯 Go 路径所需的 model.onnx、
// lexicon.txt、tokens.txt 与四个规则 FST；model.int8.onnx 与 dict/ 不使用。
//
// 可通过 WithModelFile / WithNoise / WithSilenceScale / WithSessionOptions 等调整。
func New(modelDir string, opts ...Option) (*Synthesizer, error) {
	if modelDir == "" {
		return nil, fmt.Errorf("melotts: modelDir is empty")
	}
	cfg := defaultConfig()
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.speed <= 0 {
		return nil, ErrInvalidSpeed
	}
	if cfg.lengthScale <= 0 {
		return nil, ErrInvalidLengthScale
	}
	fe, err := NewFrontend(modelDir, opts...)
	if err != nil {
		return nil, err
	}
	modelPath := resolvePath(modelDir, cfg.modelFile)
	raw, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, fmt.Errorf("melotts: read model %s: %w", modelPath, err)
	}
	sess, err := onnx.NewSessionWithOptions(raw, cfg.sessionOption...)
	if err != nil {
		return nil, fmt.Errorf("melotts: create onnx session: %w", err)
	}
	meta := sess.Metadata()
	sr, err := metaInt64(meta, "sample_rate", 0)
	if err != nil {
		return nil, fmt.Errorf("melotts: metadata sample_rate: %w", err)
	}
	if sr <= 0 {
		return nil, fmt.Errorf("melotts: missing/invalid metadata sample_rate=%q", meta["sample_rate"])
	}
	addBlank, err := metaInt64(meta, "add_blank", 0)
	if err != nil {
		return nil, fmt.Errorf("melotts: metadata add_blank: %w", err)
	}
	fe.addBlank = addBlank != 0 && meta["frontend"] != "characters"
	nSpeakers, err := metaInt64(meta, "n_speakers", 1)
	if err != nil {
		return nil, fmt.Errorf("melotts: metadata n_speakers: %w", err)
	}
	speakerID := cfg.speakerID
	if nSpeakers == 1 {
		speakerID, err = metaInt64(meta, "speaker_id", 0)
		if err != nil {
			return nil, fmt.Errorf("melotts: metadata speaker_id: %w", err)
		}
	}
	return &Synthesizer{
		fe:         fe,
		sess:       sess,
		cfg:        cfg,
		sampleRate: int(sr),
		speakerID:  speakerID,
	}, nil
}

// Tokenize 暴露文本前端结果（不运行模型）。
func (s *Synthesizer) Tokenize(text string) ([]Sentence, error) {
	if s == nil || s.fe == nil {
		return nil, fmt.Errorf("melotts: nil synthesizer")
	}
	return s.fe.Tokenize(text)
}

// Synthesize 合成整段文本并返回拼接后的音频。默认 silence_scale=0.2，与 N150 当前
// 服务一致；与原始模型输出对比时可传 WithSynthSilenceScale(1.0) 并关闭噪声：
//
//	res, err := synth.Synthesize("你好世界。", melotts.WithSynthNoise(0, 0),
//	    melotts.WithSynthSilenceScale(1.0))
func (s *Synthesizer) Synthesize(text string, opts ...SynthOption) (Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, err := s.prepareParams(opts)
	if err != nil {
		return Result{}, err
	}
	sentences, err := s.fe.Tokenize(text)
	if err != nil {
		return Result{}, err
	}
	if len(sentences) == 0 {
		return Result{}, ErrNoText
	}
	res := Result{SampleRate: s.sampleRate, Sentences: sentences}
	for _, sent := range sentences {
		samples, err := s.runSentence(sent, p)
		if err != nil {
			return Result{}, err
		}
		samples = scaleSilence(samples, s.sampleRate, p.silenceScale)
		res.Samples = append(res.Samples, samples...)
	}
	return res, nil
}

// SynthesizeStream 按句合成并回调 emit。首段延迟约等于第一句推理时间；emit 返回
// 错误会中止后续句子并把该错误返回。回调在会话锁内执行，不要在回调里再次调用
// Synthesize/SynthesizeStream（会死锁），可先复制 Samples 后交给其它 goroutine。
func (s *Synthesizer) SynthesizeStream(text string, emit func(Chunk) error, opts ...SynthOption) error {
	if emit == nil {
		return ErrNilEmit
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p, err := s.prepareParams(opts)
	if err != nil {
		return err
	}
	sentences, err := s.fe.Tokenize(text)
	if err != nil {
		return err
	}
	if len(sentences) == 0 {
		return ErrNoText
	}
	for i, sent := range sentences {
		samples, err := s.runSentence(sent, p)
		if err != nil {
			return err
		}
		samples = scaleSilence(samples, s.sampleRate, p.silenceScale)
		if err := emit(Chunk{
			Samples:       samples,
			SampleRate:    s.sampleRate,
			SentenceIndex: i,
			Final:         i == len(sentences)-1,
		}); err != nil {
			return err
		}
	}
	return nil
}

// prepareParams 合并默认参数与单次覆盖并校验。
func (s *Synthesizer) prepareParams(opts []SynthOption) (synthParams, error) {
	p := newSynthParams(s.cfg)
	for _, opt := range opts {
		if opt != nil {
			opt(&p)
		}
	}
	if p.speed <= 0 {
		return synthParams{}, ErrInvalidSpeed
	}
	if p.lengthScale <= 0 {
		return synthParams{}, ErrInvalidLengthScale
	}
	return p, nil
}

// runSentence 把一句 token/tone 序列送入 ONNX 模型。
func (s *Synthesizer) runSentence(sent Sentence, p synthParams) ([]float32, error) {
	L := len(sent.X)
	if L == 0 {
		return nil, ErrNoText
	}
	if len(sent.XTones) != L {
		return nil, fmt.Errorf("melotts: sentence %q has X length %d and tones length %d", sent.Text, L, len(sent.XTones))
	}
	lengthScale := float32(p.lengthScale)
	if p.speed != 1 && p.speed > 0 {
		lengthScale = float32(1.0 / p.speed)
	}
	inputs := map[string]tensor.Tensor{
		"x":             tensor.NewDense[int64](tensor.Shape{1, L}, append([]int64(nil), sent.X...)),
		"x_lengths":     tensor.NewDense[int64](tensor.Shape{1}, []int64{int64(L)}),
		"tones":         tensor.NewDense[int64](tensor.Shape{1, L}, append([]int64(nil), sent.XTones...)),
		"sid":           tensor.NewDense[int64](tensor.Shape{1}, []int64{s.speakerID}),
		"noise_scale":   tensor.NewDense[float32](tensor.Shape{1}, []float32{float32(p.noiseScale)}),
		"length_scale":  tensor.NewDense[float32](tensor.Shape{1}, []float32{lengthScale}),
		"noise_scale_w": tensor.NewDense[float32](tensor.Shape{1}, []float32{float32(p.noiseScaleW)}),
	}
	// 只传模型实际声明的输入，便于不同导出省略可选输入（当前 MeloTTS 有 7 个）。
	valid := make(map[string]bool)
	for _, name := range s.sess.InputNames() {
		valid[name] = true
	}
	for name := range inputs {
		if !valid[name] {
			delete(inputs, name)
		}
	}
	out, err := s.sess.RunWithNames(inputs)
	if err != nil {
		return nil, fmt.Errorf("melotts: run model: %w", err)
	}
	var y tensor.Tensor
	if v, ok := out["y"]; ok {
		y = v
	} else if len(out) == 1 {
		for _, v := range out {
			y = v
		}
	} else {
		return nil, fmt.Errorf("%w: no output named y (outputs=%v)", ErrModelOutput, outputNames(out))
	}
	dense, ok := y.(*tensor.Dense[float32])
	if !ok {
		return nil, fmt.Errorf("%w: output y has type %T, want *tensor.Dense[float32]", ErrModelOutput, y)
	}
	data := dense.Data()
	if len(data) == 0 {
		return nil, fmt.Errorf("%w: empty output y", ErrModelOutput)
	}
	outSamples := append([]float32(nil), data...)
	for i, v := range outSamples {
		if !isFinite32(v) {
			return nil, fmt.Errorf("%w: non-finite sample at %d", ErrModelOutput, i)
		}
	}
	return outSamples, nil
}

// outputNames 返回输出 map 的键，仅用于错误信息。
func outputNames(m map[string]tensor.Tensor) []string {
	names := make([]string, 0, len(m))
	for k := range m {
		names = append(names, k)
	}
	return names
}

func isFinite32(v float32) bool {
	return !(v != v) && v <= 3.4028235e38 && v >= -3.4028235e38
}

// metaInt64 解析 metadata 中的十进制整数；缺失时返回默认值。
func metaInt64(meta map[string]string, key string, def int64) (int64, error) {
	raw, ok := meta[key]
	if !ok || strings.TrimSpace(raw) == "" {
		return def, nil
	}
	v, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid integer %q", raw)
	}
	return v, nil
}
