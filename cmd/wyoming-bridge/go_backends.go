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
	ttsSampleRate int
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
func configureGoBackends(b *bridge, ttsBackend, asrBackend, melottsDir, sensevoiceDir, asrModel string) error {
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
		st.asr = rec
		log.Printf("ASR backend: go (in-process stt/sensevoice, dir=%s, model=%s, format=%s, language=auto, itn=false)", sensevoiceDir, selection, rec.ModelFormat())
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
