package melotts

import "github.com/Kazuhito00/onnx-purego-interpreter/onnx"

// 本包默认配置与 N150 当前 MeloTTS 服务对齐：
//   - 规则顺序 date.fst, number.fst, phone.fst, new_heteronym.fst
//   - noise_scale=0.667, noise_scale_w=0.8, length_scale=1.0
//   - silence_scale=0.2（sherpa-onnx 的 ScaleSilence 后处理）
//
// 注：模型目录中的 model.int8.onnx、dict/ 不是当前纯 Go 路径的必需文件；
// 本包只加载 model.onnx、tokens.txt、lexicon.txt 与四个规则 FST。

type config struct {
	modelFile     string
	lexiconFile   string
	tokensFile    string
	ruleFSTs      []string
	noiseScale    float64
	noiseScaleW   float64
	lengthScale   float64
	speed         float64
	silenceScale  float64
	speakerID     int64
	sessionOption []onnx.SessionOption
}

func defaultConfig() config {
	return config{
		modelFile:    "model.onnx",
		lexiconFile:  "lexicon.txt",
		tokensFile:   "tokens.txt",
		ruleFSTs:     []string{"date.fst", "number.fst", "phone.fst", "new_heteronym.fst"},
		noiseScale:   0.667,
		noiseScaleW:  0.8,
		lengthScale:  1.0,
		speed:        1.0,
		silenceScale: 0.2,
	}
}

// Option 配置 New/NewFrontend 的加载与默认合成参数。
type Option func(*config)

// WithModelFile 覆盖模型文件名/路径（相对路径基于 modelDir）；默认 model.onnx。
func WithModelFile(path string) Option { return func(c *config) { c.modelFile = path } }

// WithLexiconFile 覆盖 lexicon 文件名/路径；默认 lexicon.txt。
func WithLexiconFile(path string) Option { return func(c *config) { c.lexiconFile = path } }

// WithTokensFile 覆盖 tokens 文件名/路径；默认 tokens.txt。
func WithTokensFile(path string) Option { return func(c *config) { c.tokensFile = path } }

// WithRuleFSTs 覆盖规则 FST 文件名/路径与顺序。不调用时默认使用
// date.fst, number.fst, phone.fst, new_heteronym.fst。传入 WithRuleFSTs()
// （空列表）将禁用文本规则。
func WithRuleFSTs(names ...string) Option {
	return func(c *config) {
		c.ruleFSTs = append([]string{}, names...)
	}
}

// WithNoise 设置默认 noise_scale 与 noise_scale_w（默认 0.667、0.8）。
func WithNoise(scale, scaleW float64) Option {
	return func(c *config) { c.noiseScale, c.noiseScaleW = scale, scaleW }
}

// WithLengthScale 设置默认 length_scale（默认 1.0）；合成时非 1 的 speed 会覆盖它。
func WithLengthScale(v float64) Option { return func(c *config) { c.lengthScale = v } }

// WithSpeed 设置默认语速（默认 1.0）；必须大于 0。
func WithSpeed(v float64) Option { return func(c *config) { c.speed = v } }

// WithSilenceScale 设置默认静音压缩系数（默认 0.2，与 N150 当前服务一致；
// 1.0 表示不压缩，适合与原始模型输出对比）。
func WithSilenceScale(v float64) Option { return func(c *config) { c.silenceScale = v } }

// WithSpeakerID 设置多说话人模型的 sid；n_speakers==1 时会按 sherpa 语义改用
// metadata speaker_id（当前 MeloTTS 模型为 1），此选项不生效。
func WithSpeakerID(id int64) Option { return func(c *config) { c.speakerID = id } }

// WithSessionOptions 透传 onnx.Session 选项（例如 onnx.WithRandomSeed 用于可复现噪声）。
func WithSessionOptions(opts ...onnx.SessionOption) Option {
	return func(c *config) { c.sessionOption = append(c.sessionOption, opts...) }
}

// synthParams 是一次合成调用的参数。
type synthParams struct {
	speed        float64
	lengthScale  float64
	noiseScale   float64
	noiseScaleW  float64
	silenceScale float64
}

func newSynthParams(c config) synthParams {
	return synthParams{
		speed:        c.speed,
		lengthScale:  c.lengthScale,
		noiseScale:   c.noiseScale,
		noiseScaleW:  c.noiseScaleW,
		silenceScale: c.silenceScale,
	}
}

// SynthOption 覆盖单次合成的参数；零值是合法取值（如 noise=0、silence=1.0）。
type SynthOption func(*synthParams)

// WithSynthSpeed 覆盖本次语速；必须大于 0。speed!=1 时等价于按 sherpa 语义把
// length_scale 设为 1/speed。
func WithSynthSpeed(v float64) SynthOption { return func(p *synthParams) { p.speed = v } }

// WithSynthLengthScale 覆盖本次 length_scale。
func WithSynthLengthScale(v float64) SynthOption {
	return func(p *synthParams) { p.lengthScale = v }
}

// WithSynthNoise 覆盖本次 noise_scale 与 noise_scale_w；0 表示关闭对应噪声。
// 注意：noise_scale_w=0 只关闭 SDP 分支噪声；prior 噪声由 noise_scale 控制。
func WithSynthNoise(scale, scaleW float64) SynthOption {
	return func(p *synthParams) { p.noiseScale, p.noiseScaleW = scale, scaleW }
}

// WithSynthSilenceScale 覆盖本次静音压缩系数；1.0 表示不压缩。
func WithSynthSilenceScale(v float64) SynthOption {
	return func(p *synthParams) { p.silenceScale = v }
}
