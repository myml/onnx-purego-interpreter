package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log"
	"strings"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

// 纯 Go 后端原型：TTS 直接调用 tts/melotts，ASR 直接调用 stt/sensevoice。
// 默认（http）路径不加载任何模型；只有显式 -tts-backend=go / -asr-backend=go
// 时才在启动阶段加载对应模型。两个后端相互独立，可只开其中一个。

const goTTSSampleRate = 44100

// goBackendState 保存进程内加载的模型句柄；nil 表示对应 go 后端未启用。
type goBackendState struct {
	tts           *melotts.Synthesizer
	asr           *sensevoice.Recognizer
	asrLong       *sensevoice.LongTranscriber // 长音频分段识别（默认启用；短音频单段透传）
	ttsSampleRate int
}

// goBackendOptions 是 configureGoBackends 的可选配置；不传时保持旧行为（VAD 分段默认启用、
// 自动查找 VAD、最大段长 10 s）。用指针区分"未指定"与"显式关闭"。
type goBackendOptions struct {
	VADEnabled    *bool
	VADModelPath  string
	VADMaxSeconds float64
}

// buildGoVADConfig 根据 SenseVoice 目录与 options 构造长音频分段配置：
//   - 默认启用分段（短音频 ≤ MaxSegmentSeconds 原样单段，不改变既有行为）；
//   - VADEnabled 显式 false → Disabled=true（整段识别，长音频高内存）；
//   - VADModelPath 为空时用 vad.DiscoverModelPath(sensevoiceDir) 自动查找 Silero VAD，
//     找不到则由 vad.Segmenter 回退能量分段（不阻止启动）；
//   - VADMaxSeconds==0 用默认 10 s；非 0 非法值（如 -1/1/16）会在 NewLongTranscriber 报错。
func buildGoVADConfig(sensevoiceDir string, opts goBackendOptions) vad.Config {
	cfg := vad.DefaultConfig()
	if opts.VADEnabled != nil {
		cfg.Disabled = !*opts.VADEnabled
	}
	if opts.VADMaxSeconds != 0 {
		cfg.MaxSegmentSeconds = opts.VADMaxSeconds
	}
	cfg.VADModelPath = strings.TrimSpace(opts.VADModelPath)
	if cfg.VADModelPath == "" && !cfg.Disabled {
		cfg.VADModelPath = vad.DiscoverModelPath(sensevoiceDir)
	}
	return cfg
}

// normalizeBackend 规范化后端名；空串视为 http，保持旧启动方式不变。
func normalizeBackend(name string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "http":
		return "http", nil
	case "go":
		return "go", nil
	default:
		return "", fmt.Errorf("unsupported backend %q (use http or go)", name)
	}
}

// goASRModelSelection 把 -asr-model 的取值映射到 stt/sensevoice 的 Model 选项。
// 该 flag 在 http 模式下仍是 FunASR 的模型名（默认 sensevoice）；在 go 模式下：
//   - "" / "sensevoice" / "auto" -> "auto"（默认保持 FunASR 无标点、自动语种）
//   - "fp32" / "int8"            -> 对应精度（int8 内存明显更小）
func goASRModelSelection(value string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "sensevoice", "auto":
		return "auto", nil
	case "fp32":
		return "fp32", nil
	case "int8":
		return "int8", nil
	default:
		return "", fmt.Errorf("invalid -asr-model %q for go ASR backend (use auto|fp32|int8; default sensevoice means auto)", value)
	}
}

// configureGoBackends 校验并加载启用的 go 后端。只加 -tts-backend=go 时不会加载
// ASR 模型，反之亦然；都启用时两个模型同时驻留，8GB 机器需谨慎（见 README）。
func configureGoBackends(b *bridge, ttsBackend, asrBackend, melottsDir, sensevoiceDir, asrModel string, opts ...goBackendOptions) error {
	tb, err := normalizeBackend(ttsBackend)
	if err != nil {
		return fmt.Errorf("tts-backend: %w", err)
	}
	ab, err := normalizeBackend(asrBackend)
	if err != nil {
		return fmt.Errorf("asr-backend: %w", err)
	}
	b.ttsBackend = tb
	b.asrBackend = ab
	// 流式 ASR 会话的 VAD 配置：默认自动发现 Silero；即使 ASR 后端是 http 也保留
	// （会话按 VAD/静音边界切段，再交给选定的 ASR 后端）。流式 UI 需要较快返回部分
	// 结果，因此最大段长限制为 6s；显式关闭 VAD 时只用能量回退。
	streamVAD := buildGoVADConfig(sensevoiceDir, func() goBackendOptions {
		if len(opts) > 0 {
			return opts[0]
		}
		return goBackendOptions{}
	}())
	if len(opts) > 0 && opts[0].VADEnabled != nil && !*opts[0].VADEnabled {
		streamVAD.VADModelPath = ""
	}
	if streamVAD.MaxSegmentSeconds > 4 {
		streamVAD.MaxSegmentSeconds = 4
	}
	if streamVAD.MergeGapSeconds > 0.6 {
		// 流式 UI 用更短的停顿阈值尽快出首段文本；长音频离线仍用 1.0s 默认。
		streamVAD.MergeGapSeconds = 0.6
	}
	streamVAD.Disabled = false
	b.asrStreamVAD = streamVAD
	if tb == "http" && ab == "http" {
		return nil
	}
	st := b.goState
	if st == nil {
		st = &goBackendState{}
		b.goState = st
	}
	if tb == "go" {
		if strings.TrimSpace(melottsDir) == "" {
			return errors.New("tts-backend=go requires -melotts-dir")
		}
		synth, err := melotts.New(melottsDir)
		if err != nil {
			return fmt.Errorf("load go TTS (melotts dir %q): %w", melottsDir, err)
		}
		st.tts = synth
		st.ttsSampleRate = goTTSSampleRate
		log.Printf("TTS backend: go (in-process tts/melotts, dir=%s, sample_rate=%d)", melottsDir, st.ttsSampleRate)
	} else {
		log.Printf("TTS backend: http (%s)", b.ttsURL)
	}
	if ab == "go" {
		selection, err := goASRModelSelection(asrModel)
		if err != nil {
			return err
		}
		if strings.TrimSpace(sensevoiceDir) == "" {
			return errors.New("asr-backend=go requires -sensevoice-dir")
		}
		rec, err := sensevoice.New(sensevoiceDir, sensevoice.Options{
			Model:    selection,
			Language: "auto", // 与现网 FunASR 一致：自动语种；强制错误语种可能退化
			ITN:      false,  // 与现网 FunASR 一致：无标点/数字 ITN
		})
		if err != nil {
			return fmt.Errorf("load go ASR (sensevoice dir %q, model %q): %w", sensevoiceDir, selection, err)
		}
		var vadOpts goBackendOptions
		if len(opts) > 0 {
			vadOpts = opts[0]
		}
		vadCfg := buildGoVADConfig(sensevoiceDir, vadOpts)
		longRec, err := sensevoice.NewLongTranscriber(rec, vadCfg)
		if err != nil {
			return fmt.Errorf("configure go ASR long-audio segmentation: %w", err)
		}
		info := longRec.SegmentationInfo()
		st.asr = rec
		st.asrLong = longRec
		log.Printf("ASR backend: go (in-process stt/sensevoice, dir=%s, model=%s, format=%s, language=auto, itn=false)", sensevoiceDir, selection, rec.ModelFormat())
		log.Printf("ASR long-audio segmentation: max=%.1fs mode=%s vad_loaded=%v vad_model=%q vad_err=%q",
			info.MaxSegmentSeconds, info.Mode, info.VADLoaded, info.VADModelPath, info.VADError)
	} else {
		log.Printf("ASR backend: http (%s)", b.asrURL)
	}
	return nil
}

// transcribeGo 处理 go ASR 后端。bridge 的 Wyoming 与 Web UI 调用方均传入
// 16 kHz / 单声道 / 16-bit PCM（UI 由 ffmpeg 转码或 WAV 快速路径得到；Home
// Assistant 通常也是 16k mono s16le）。其它格式不做隐式重采样，直接返回错误。
func (b *bridge) transcribeGo(pcm []byte, f audioFormat) (string, error) {
	st := b.goState
	if st == nil || st.asr == nil {
		return "", errors.New("go ASR backend is not configured")
	}
	if f.Rate != 16000 || f.Width != 2 || f.Channels != 1 {
		return "", fmt.Errorf("go ASR backend requires 16 kHz mono 16-bit PCM, got %d Hz / %d-bit / %d channel(s)", f.Rate, f.Width*8, f.Channels)
	}
	if len(pcm) == 0 {
		return "", errors.New("empty audio")
	}
	if len(pcm)%2 != 0 {
		return "", fmt.Errorf("go ASR backend: odd PCM byte length %d", len(pcm))
	}
	samples := make([]int16, len(pcm)/2)
	for i := range samples {
		samples[i] = int16(binary.LittleEndian.Uint16(pcm[2*i:]))
	}
	b.asrMu.Lock()
	defer b.asrMu.Unlock()
	if st.asrLong != nil {
		// 短音频（≤10 s）在 LongTranscriber 内原样单段；长音频按 Silero VAD/能量切段后逐段识别、
		// 拼接文本（每段 ≤10 s，避免 42 s 整段约 9.7 GB 的峰值内存）。
		res, err := st.asrLong.TranscribeInt16(samples)
		if err != nil {
			return "", err
		}
		return res.Text, nil
	}
	res, err := st.asr.TranscribeInt16(samples)
	if err != nil {
		return "", err
	}
	return res.Text, nil
}

// float32ToPCM16 把 float32 波形转成小端 PCM16，与现网 Python 服务的 WAV 口径
// (np.clip(samples, -1, 1) * 32767.0).astype("<i2") 一致：先把样本夹到 [-1,1]，
// 乘 32767 后向零截断，不做四舍五入。模型 y 经过 tanh，正常范围就在 [-1,1]。
func float32ToPCM16(samples []float32) []byte {
	out := make([]byte, len(samples)*2)
	for i, v := range samples {
		if v != v { // NaN 防御；melotts 正常输出已校验 finite
			v = 0
		}
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		x := float64(v) * 32767.0
		binary.LittleEndian.PutUint16(out[2*i:], uint16(int16(x)))
	}
	return out
}

// synthesizeGo 用进程内 melotts 生成一整段 WAV 对应的 PCM16 数据。
func (b *bridge) synthesizeGo(text string, speed, silenceScale float64) (*wavData, error) {
	st := b.goState
	if st == nil || st.tts == nil {
		return nil, errors.New("go TTS backend is not configured")
	}
	// 与 HTTP 路径一致：整段合成为一次请求，用 bridge 级锁串行化；melotts
	// 内部还有自己的 Session 锁，流式路径不持有这把锁。
	b.ttsMu.Lock()
	defer b.ttsMu.Unlock()
	res, err := st.tts.Synthesize(text,
		melotts.WithSynthSpeed(speed),
		melotts.WithSynthSilenceScale(silenceScale),
	)
	if err != nil {
		return nil, err
	}
	if res.SampleRate <= 0 {
		return nil, fmt.Errorf("melotts returned invalid sample rate %d", res.SampleRate)
	}
	return &wavData{
		Format: audioFormat{Rate: res.SampleRate, Width: 2, Channels: 1},
		PCM:    float32ToPCM16(res.Samples),
	}, nil
}

// openGoTTSStream 用 melotts.SynthesizeStream + io.Pipe 模拟原 HTTP 流式接口：
// 返回的 body 是 raw PCM16（小端）流，format 与原 MeloTTS 服务一致（44.1kHz/16bit/mono）。
// 每完成一句就写出一段；末句完成后关闭 pipe；错误通过 CloseWithError 传给读端，
// 因此现有 readFirstPCM/readRestPCM 与 speak、UI 流式处理逻辑无需改动。
func (b *bridge) openGoTTSStream(ctx context.Context, text string) (*ttsStream, error) {
	st := b.goState
	if st == nil || st.tts == nil {
		return nil, errors.New("go TTS backend is not configured")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	// 先做纯文本前端检查：无 token / OOV 在开流前就返回错误，而不是让读端收到
	// 一个没有字节的 pipe 错误。前端只读、开销很小。
	sents, err := st.tts.Tokenize(text)
	if err != nil {
		return nil, err
	}
	if len(sents) == 0 {
		return nil, melotts.ErrNoText
	}
	current := b.settings.Get()
	rate := st.ttsSampleRate
	if rate <= 0 {
		rate = goTTSSampleRate
	}
	format := audioFormat{Rate: rate, Width: 2, Channels: 1}
	pr, pw := io.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		err := st.tts.SynthesizeStream(text, func(chunk melotts.Chunk) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			pcm := float32ToPCM16(chunk.Samples)
			if len(pcm) == 0 {
				return nil
			}
			_, werr := pw.Write(pcm)
			return werr
		}, melotts.WithSynthSpeed(current.Speed), melotts.WithSynthSilenceScale(current.SilenceScale))
		if err != nil {
			_ = pw.CloseWithError(err)
			return
		}
		_ = pw.Close()
	}()
	// 调用方取消 ctx（UI 客户端断开）时关闭读端，让阻塞的读立即返回，并让下一次
	// emit 写入失败，从而不再继续合成后续句子；已开始的句子无法中断模型计算，
	// 但不会再开始下一句。
	go func() {
		select {
		case <-ctx.Done():
			_ = pr.CloseWithError(ctx.Err())
		case <-done:
		}
	}()
	return &ttsStream{body: pr, format: format}, nil
}

// decodeUploadedWAV16kMono 是 go ASR 后端的纯 Go 快速路径：仅接受 16kHz/单声道/
// 16-bit PCM WAV。其它 WAV（44.1k、立体声、24-bit 等）返回 false，由 UI 继续走
// ffmpeg 转码。不做过重采样/混音，避免在网关里引入隐藏的音频质量差异。
func decodeUploadedWAV16kMono(data []byte) ([]byte, bool) {
	wav, err := parseWAV(data)
	if err != nil {
		return nil, false
	}
	if wav.Format.Rate != 16000 || wav.Format.Width != 2 || wav.Format.Channels != 1 {
		return nil, false
	}
	return wav.PCM, true
}
