// 本文件实现 voice-api 的两个后端适配器：MeloTTS（tts/melotts）与 SenseVoice（stt/sensevoice）。
//
// 设计要点：
//   - 懒加载：New 时不加载模型，首次成功/失败的请求才加载；避免 N150 8 GB 上无请求即占内存。
//     可通过 -preload 在启动时加载（便于尽早暴露模型问题）。
//   - 加载失败会缓存并返回 ErrUnavailable（HTTP 503），不会每个请求都重新尝试加载。
//   - 每个后端内部用互斥锁串行化模型调用：MeloTTS 的 Synthesizer 自身也带锁；SenseVoice 的
//     Recognizer 带锁。两个后端之间不共享锁（TTS 与 ASR 可并行，但内存相加，N150 需注意）。
//   - 所有公开类型/函数名保持英文，注释用中文。
package main

import (
	"errors"
	"fmt"
	"log"
	"strings"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

var (
	// errBackendDisabled 表示对应后端被 -enable-tts=false / -enable-asr=false 关闭。
	errBackendDisabled = errors.New("voice-api: backend disabled")
	// errBackendUnavailable 表示后端模型加载失败（磁盘/格式/内存等），应返回 503。
	errBackendUnavailable = errors.New("voice-api: backend unavailable")
)

// backendStatus 是 /health 中每个后端的加载状态。
type backendStatus struct {
	Enabled bool   `json:"enabled"`
	Loaded  bool   `json:"loaded"`
	Error   string `json:"error,omitempty"`
}

// ttsService 是 TTS 后端的抽象，便于用 fake 做单元测试。
// Synthesize 返回整段单声道 float32 样本与采样率（MeloTTS 为 44100）。
// SynthesizeStream 按句回调 emit（每句一段 float32 样本）；emit 在模型会话锁内同步执行，
// 回调实现应快速写完并 flush，不要在回调中再次调用本 TTS 服务（会死锁）。
type ttsService interface {
	Synthesize(text string, speed, silenceScale float64) (samples []float32, sampleRate int, err error)
	SynthesizeStream(text string, speed, silenceScale float64, emit func(samples []float32, sampleRate int, final bool) error) error
	Status() backendStatus
	Warm() error
}

// asrService 是 ASR 后端的抽象。Transcribe 接收 16 kHz 单声道 float32 样本（[-1,1)）。
type asrService interface {
	Transcribe(pcm []float32) (string, error)
	Status() backendStatus
	Warm() error
}

// melottsService 是 MeloTTS 的懒加载封装。线程安全。
type melottsService struct {
	enabled   bool
	dir       string
	modelFile string

	mu      sync.Mutex
	synth   *melotts.Synthesizer
	loaded  bool
	loadErr error
}

// newMelottsService 创建 MeloTTS 服务；enabled=false 时所有调用返回 errBackendDisabled。
func newMelottsService(enabled bool, dir, modelFile string) *melottsService {
	return &melottsService{enabled: enabled, dir: dir, modelFile: strings.TrimSpace(modelFile)}
}

// get 返回已加载的合成器；首次调用时加载模型（失败则缓存错误）。持锁时间包含加载过程。
func (s *melottsService) get() (*melotts.Synthesizer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.enabled {
		return nil, errBackendDisabled
	}
	if s.loaded {
		if s.loadErr != nil {
			return nil, s.loadErr
		}
		return s.synth, nil
	}
	s.loaded = true
	opts := make([]melotts.Option, 0, 1)
	if s.modelFile != "" {
		opts = append(opts, melotts.WithModelFile(s.modelFile))
	}
	synth, err := melotts.New(s.dir, opts...)
	if err != nil {
		s.loadErr = fmt.Errorf("%w: load MeloTTS model from %q: %v", errBackendUnavailable, s.dir, err)
		return nil, s.loadErr
	}
	s.synth = synth
	return s.synth, nil
}

// Warm 立即加载模型（-preload 使用）；未启用时返回 nil。
func (s *melottsService) Warm() error {
	if !s.enabled {
		return nil
	}
	_, err := s.get()
	return err
}

// Status 返回加载状态（供 /health）。
func (s *melottsService) Status() backendStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := backendStatus{Enabled: s.enabled}
	if s.loaded && s.loadErr == nil {
		st.Loaded = true
	}
	if s.loadErr != nil {
		st.Error = s.loadErr.Error()
	}
	return st
}

// Synthesize 合成整段文本；speed/silenceScale 通过 WithSynthSpeed / WithSynthSilenceScale 传入。
func (s *melottsService) Synthesize(text string, speed, silenceScale float64) ([]float32, int, error) {
	synth, err := s.get()
	if err != nil {
		return nil, 0, err
	}
	res, err := synth.Synthesize(text,
		melotts.WithSynthSpeed(speed),
		melotts.WithSynthSilenceScale(silenceScale),
	)
	if err != nil {
		return nil, 0, err
	}
	return res.Samples, res.SampleRate, nil
}

// SynthesizeStream 按句合成并通过 emit 回调返回；每句一次回调。
func (s *melottsService) SynthesizeStream(text string, speed, silenceScale float64, emit func(samples []float32, sampleRate int, final bool) error) error {
	if emit == nil {
		return melotts.ErrNilEmit
	}
	synth, err := s.get()
	if err != nil {
		return err
	}
	return synth.SynthesizeStream(text, func(c melotts.Chunk) error {
		return emit(c.Samples, c.SampleRate, c.Final)
	}, melotts.WithSynthSpeed(speed), melotts.WithSynthSilenceScale(silenceScale))
}

// senseVoiceService 是 SenseVoice 的懒加载封装。语言/ITN 在加载时固定（来自 flags）。
type senseVoiceService struct {
	enabled  bool
	dir      string
	model    string
	language string
	itn      bool
	vadCfg   vad.Config

	mu      sync.Mutex
	rec     *sensevoice.Recognizer
	long    *sensevoice.LongTranscriber // 长音频分段识别（默认启用；短音频/关闭时透传单段）
	loaded  bool
	loadErr error
}

// newSenseVoiceService 创建 SenseVoice 服务；enabled=false 时所有调用返回 errBackendDisabled。
func newSenseVoiceService(enabled bool, dir, model, language string, itn bool, vadCfg vad.Config) *senseVoiceService {
	return &senseVoiceService{enabled: enabled, dir: dir, model: model, language: language, itn: itn, vadCfg: vadCfg}
}

// get 返回已加载的识别器；首次调用时加载（fp32 约 1 s，int8 约 0.2 s；内存见 README）。
func (s *senseVoiceService) get() (*sensevoice.Recognizer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.enabled {
		return nil, errBackendDisabled
	}
	if s.loaded {
		if s.loadErr != nil {
			return nil, s.loadErr
		}
		return s.rec, nil
	}
	s.loaded = true
	rec, err := sensevoice.New(s.dir, sensevoice.Options{
		Model:    s.model,
		Language: s.language,
		ITN:      s.itn,
	})
	if err != nil {
		s.loadErr = fmt.Errorf("%w: load SenseVoice model from %q: %v", errBackendUnavailable, s.dir, err)
		return nil, s.loadErr
	}
	long, err := sensevoice.NewLongTranscriber(rec, s.vadCfg)
	if err != nil {
		s.loadErr = fmt.Errorf("%w: configure long-audio segmentation: %v", errBackendUnavailable, err)
		return nil, s.loadErr
	}
	s.rec = rec
	s.long = long
	if info := long.SegmentationInfo(); info.Mode != "disabled" {
		log.Printf("voice-api: ASR long-audio segmentation: mode=%s max=%.1fs vad_loaded=%v vad_model=%q vad_err=%q",
			info.Mode, info.MaxSegmentSeconds, info.VADLoaded, info.VADModelPath, info.VADError)
	}
	return s.rec, nil
}

// Warm 立即加载模型（-preload 使用）；未启用时返回 nil。
func (s *senseVoiceService) Warm() error {
	if !s.enabled {
		return nil
	}
	_, err := s.get()
	return err
}

// Status 返回加载状态（供 /health）。
func (s *senseVoiceService) Status() backendStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := backendStatus{Enabled: s.enabled}
	if s.loaded && s.loadErr == nil {
		st.Loaded = true
	}
	if s.loadErr != nil {
		st.Error = s.loadErr.Error()
	}
	return st
}

// Transcribe 识别 16 kHz 单声道 PCM（默认 Language/ITN 来自服务配置）。
// 直接返回 sensevoice 的哨兵错误（ErrAudioTooShort 等），由 handler 映射为 HTTP 400。
func (s *senseVoiceService) Transcribe(pcm []float32) (string, error) {
	rec, err := s.get()
	if err != nil {
		return "", err
	}
	if s.long != nil {
		res, err := s.long.Transcribe(pcm)
		if err != nil {
			return "", err
		}
		return res.Text, nil
	}
	res, err := rec.Transcribe(pcm)
	if err != nil {
		return "", err
	}
	return res.Text, nil
}
