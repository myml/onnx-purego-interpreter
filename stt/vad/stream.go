package vad

import (
	"errors"
	"math"
	"sync"
)

// Stream 是 16 kHz 单声道 PCM 的在线 VAD 分段器。
//
// 与 Segmenter.Split（面向已经录完的长音频，每次从零开始）不同，Stream 跨多次
// Process 调用维护 Silero VAD 的 LSTM state/context，只在静音达到 MergeGapSeconds
// 或语音达到 MaxSegmentSeconds 时吐出一段。它返回的 Segment 下标是相对整个流
// （已追加样本总数）的绝对值，供调用方从自己的 PCM 缓冲里切片。
//
// 它不负责 ASR；调用方拿到 Segment 后自行送 stt/sensevoice。VAD 模型加载失败时
// 按 Config 语义回退能量分段，Info 可查看实际模式与错误。
type Stream struct {
	mu sync.Mutex

	cfg      Config
	mode     string
	vad      *sileroVAD
	vadErr   error
	disabled bool

	state   []float32
	context []float32
	pending []float32

	totalSamples int // 已追加的实际样本数（不含 Flush 补零）
	fullSamples  int // 已按 512 帧处理的样本数
	flushed      bool

	curStart      int // 当前语音段起点（含 pre-roll）；-1 表示无活动段
	lastActiveEnd int
	lastEmitEnd   int
	silenceFrames int

	silenceGapFrames int
	preRollSamples   int
	padSamples       int
	maxSamples       int
	energyFloor      float64
	energyOverride   float64
	energyHintFrames int
}

// NewStream 创建在线 VAD 分段器。Config 语义与 NewSegmenter 相同；MaxSegmentSeconds
// 允许 [2,15]（默认 10），MergeGapSeconds 是判定停顿的静音时长，PadSeconds 同时作为
// 段前 pre-roll 和段尾 padding。
func NewStream(cfg Config) (*Stream, error) {
	cfg, err := normalizeConfig(cfg)
	if err != nil {
		return nil, err
	}
	s := &Stream{
		cfg:              cfg,
		disabled:         cfg.Disabled,
		mode:             "energy-fallback",
		state:            make([]float32, sileroStateSize),
		context:          make([]float32, overlapSamples),
		curStart:         -1,
		silenceGapFrames: int(math.Ceil(cfg.MergeGapSeconds / FrameSeconds)),
		padSamples:       int(math.Round(cfg.PadSeconds * SampleRate)),
		preRollSamples:   int(math.Round(cfg.PadSeconds * SampleRate)),
		maxSamples:       int(math.Round(cfg.MaxSegmentSeconds * SampleRate)),
		energyFloor:      math.Max(0.001, cfg.EnergyAbsFloor),
		// VAD 漏检保护：Silero 判静音但每帧 RMS 仍明显高于底噪时，连续 4 帧
		// （128 ms）后覆盖为活动，避免低音量/模型误判导致整段永不返回文本。
		energyOverride: math.Max(0.005, cfg.EnergyAbsFloor*4),
	}
	if s.silenceGapFrames < 1 {
		s.silenceGapFrames = 1
	}
	if cfg.Disabled {
		s.mode = "disabled"
		return s, nil
	}
	if cfg.VADModelPath != "" {
		m, loadErr := newSileroVAD(cfg.VADModelPath)
		if loadErr != nil {
			if cfg.StrictVAD {
				return nil, loadErr
			}
			s.vadErr = loadErr
		} else {
			s.vad = m
			s.mode = "silero+energy"
		}
	}
	return s, nil
}

// Info 返回实际运行模式（与 Segmenter.Info 同结构）。
func (s *Stream) Info() Info {
	if s == nil {
		return Info{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	info := Info{
		Disabled:          s.disabled,
		Mode:              s.mode,
		VADLoaded:         s.vad != nil,
		VADModelPath:      s.cfg.VADModelPath,
		MaxSegmentSeconds: s.cfg.MaxSegmentSeconds,
	}
	if s.vadErr != nil {
		info.VADError = s.vadErr.Error()
	}
	return info
}

// Process 追加 16 kHz 单声道 float32 PCM（[-1,1]），返回本次新完成的语音段。
// 返回的下标是相对整个流的绝对样本下标（半开区间），且保证 Start < End。
func (s *Stream) Process(wave []float32) ([]Segment, error) {
	if s == nil {
		return nil, errors.New("vad: nil stream")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.flushed {
		return nil, errors.New("vad: stream already flushed")
	}
	if len(wave) == 0 {
		return nil, nil
	}
	s.pending = append(s.pending, wave...)
	s.totalSamples += len(wave)
	var out []Segment
	for len(s.pending) >= FrameSamples {
		frame := append([]float32(nil), s.pending[:FrameSamples]...)
		s.pending = append(s.pending[:0], s.pending[FrameSamples:]...)
		frameStart := s.fullSamples
		s.fullSamples += FrameSamples
		segs, err := s.processFrameLocked(frame, frameStart, FrameSamples)
		if err != nil {
			return out, err
		}
		out = append(out, segs...)
	}
	return out, nil
}

// Flush 处理不足一帧的尾部并吐出仍在进行的语音段；之后该 Stream 不可再 Process。
func (s *Stream) Flush() ([]Segment, error) {
	if s == nil {
		return nil, errors.New("vad: nil stream")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.flushed {
		return nil, nil
	}
	s.flushed = true
	var out []Segment
	if len(s.pending) > 0 {
		actual := len(s.pending)
		frame := make([]float32, FrameSamples)
		copy(frame, s.pending)
		frameStart := s.fullSamples
		s.fullSamples += FrameSamples
		segs, err := s.processFrameLocked(frame, frameStart, actual)
		if err != nil {
			return out, err
		}
		out = append(out, segs...)
		s.pending = nil
	}
	if s.curStart >= 0 {
		end := s.lastActiveEnd + s.padSamples
		if end > s.totalSamples {
			end = s.totalSamples
		}
		if end > s.curStart {
			end = s.clampEnd(s.curStart, end)
			out = append(out, Segment{Start: s.curStart, End: end})
			s.lastEmitEnd = end
		}
		s.curStart = -1
	}
	return out, nil
}

func (s *Stream) clampEnd(start, end int) int {
	if end <= start {
		end = start + 1
	}
	if end > s.totalSamples {
		end = s.totalSamples
	}
	return end
}

func (s *Stream) processFrameLocked(frame []float32, frameStart, actualLen int) ([]Segment, error) {
	if actualLen <= 0 {
		return nil, nil
	}
	if actualLen > FrameSamples {
		actualLen = FrameSamples
	}
	frameEnd := frameStart + actualLen
	active := true
	if !s.disabled {
		var sum float64
		for _, v := range frame[:actualLen] {
			sum += float64(v) * float64(v)
		}
		rms := math.Sqrt(sum / float64(actualLen))
		if s.vad != nil {
			p, err := s.vad.step(frame, s.state, s.context)
			if err != nil {
				if s.cfg.StrictVAD {
					return nil, err
				}
				s.vadErr = err
				s.vad = nil
				s.mode = "energy-fallback"
				s.energyHintFrames = 0
			} else {
				active = p > s.cfg.VADThreshold
				if active {
					s.energyHintFrames = 0
				} else if rms >= s.energyOverride {
					// Silero 漏检保护：要求连续若干帧有能量，避免瞬态脉冲触发。
					s.energyHintFrames++
					if s.energyHintFrames >= 4 {
						active = true
					}
				} else {
					s.energyHintFrames = 0
				}
			}
		}
		if s.vad == nil {
			active = rms >= s.energyFloor
			s.energyHintFrames = 0
		}
	}
	var out []Segment
	emit := func(start, end int) {
		if start < s.lastEmitEnd {
			start = s.lastEmitEnd
		}
		if end > s.totalSamples {
			end = s.totalSamples
		}
		if end <= start {
			return
		}
		out = append(out, Segment{Start: start, End: end})
		s.lastEmitEnd = end
	}
	if active {
		if s.curStart < 0 {
			s.curStart = frameStart - s.preRollSamples
			if s.curStart < 0 {
				s.curStart = 0
			}
			if s.curStart < s.lastEmitEnd {
				s.curStart = s.lastEmitEnd
			}
		}
		s.lastActiveEnd = frameEnd
		s.silenceFrames = 0
		if s.lastActiveEnd-s.curStart >= s.maxSamples {
			end := s.curStart + s.maxSamples
			if end > s.lastActiveEnd {
				end = s.lastActiveEnd
			}
			emit(s.curStart, end)
			s.curStart = -1
			s.lastActiveEnd = 0
			s.silenceFrames = 0
		}
		return out, nil
	}
	if s.curStart >= 0 {
		s.silenceFrames++
		if s.silenceFrames >= s.silenceGapFrames || frameEnd-s.curStart >= s.maxSamples {
			end := s.lastActiveEnd + s.padSamples
			if end > frameEnd {
				end = frameEnd
			}
			emit(s.curStart, end)
			s.curStart = -1
			s.lastActiveEnd = 0
			s.silenceFrames = 0
		}
	}
	return out, nil
}
