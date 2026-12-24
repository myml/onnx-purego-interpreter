// Package vad 提供纯 Go 的长音频分段：优先用 Silero VAD v5（纯 Go ONNX 推理）检测语音岛，
// 在语音岛内按"低语音概率/低能量"的搜索窗切分，保证每段不超过 MaxSegmentSeconds（默认 10 s）；
// Silero 模型缺失/加载失败/推理失败时自动回退到能量分段（A+B 回退）。
//
// 设计目标（N150 / 8 GB）：
//   - 42 s 整段送入 SenseVoice 纯 Go 解释器约需 9.7 GB 峰值 RSS，必然 OOM；切成 ≤10 s 段后
//     单段峰值约 2–3 GB（int8）或 4–5 GB（fp32），内存与 T 不再线性膨胀到整段长度。
//   - 短音频（≤ MaxSegmentSeconds）**原样返回单段**，不跑 VAD、不裁静音，保证 2 s 等短音频
//     的现有行为/测试/时间戳完全不变。
//   - 长音频：只对检测到的语音岛做识别（前后各留 PadSeconds 余量），跳过纯静音；语音岛超过
//     MaxSegmentSeconds 时按均衡目标长度切分，切点优先选 VAD 概率/能量最低的帧（停顿处）；
//     不重叠（默认无 overlap），避免重复文本。
//
// 本包不依赖 stt/sensevoice；只做分段（[]Segment，样本下标半开区间）。文本拼接/时间戳
// 聚合由 stt/sensevoice 的 LongTranscriber 负责；voice-api 与 wyoming-bridge 的 go ASR 复用它们。
package vad

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

const (
	// SampleRate 是 Silero VAD v5 / SenseVoice 要求的输入采样率（固定 16 kHz）。
	SampleRate = 16000
	// FrameSeconds 是一帧（FrameSamples=512）对应的时长（32 ms）。
	FrameSeconds = float64(FrameSamples) / float64(SampleRate)

	defaultMaxSegmentSeconds = 10.0
	defaultVADThreshold      = 0.5
	defaultMergeGapSeconds   = 1.0
	defaultPadSeconds        = 0.25
	defaultSearchWindowSecs  = 2.0
	defaultMinSegmentSeconds = 1.0
	defaultEnergyRel         = 0.20
	defaultEnergyAbsFloor    = 0.0005
)

// Config 是分段器配置。零值字段使用 DefaultConfig 的默认值；Enabled 语义由 Disabled 控制。
type Config struct {
	// Disabled 为 true 时关闭分段：Split 总是返回整段 [0,len)，即使音频超过 MaxSegmentSeconds。
	Disabled bool

	// MaxSegmentSeconds 是单段最大时长（默认 10.0；允许 [2,15]）。短音频（≤该值）原样单段。
	MaxSegmentSeconds float64

	// VADModelPath 是 Silero VAD v5 ONNX 文件路径；空字符串表示只用能量分段。
	// 可用 DiscoverModelPath(sensevoiceDir) 自动查找常见位置。
	VADModelPath string

	// VADThreshold 是 Silero 语音概率阈值（默认 0.5；必须 (0,1)）。
	VADThreshold float32

	// MergeGapSeconds 是把相邻活动帧合并为同一语音岛的最大停顿（默认 1.0 s）。
	// 例如 TTS 的自然停顿 0.3–0.8 s 会合并，>1 s 的静音会把语音岛分开（不送给 ASR）。
	MergeGapSeconds float64

	// PadSeconds 是每个语音岛前后保留的余量（默认 0.25 s），防止切掉轻声首尾。
	PadSeconds float64

	// SearchWindowSeconds 是在目标切点附近寻找低概率/低能量帧的搜索窗宽度（默认 2.0 s，±1 s）。
	SearchWindowSeconds float64

	// MinSegmentSeconds 是切分长语音岛时的单段最小长度（默认 1.0 s）。
	MinSegmentSeconds float64

	// EnergyRelThreshold / EnergyAbsFloor 控制能量回退阈值：
	// thr = max(EnergyAbsFloor, EnergyRelThreshold * p90(rms))（默认 0.20 / 0.0005）。
	EnergyRelThreshold float64
	EnergyAbsFloor     float64

	// StrictVAD 为 true 时，VADModelPath 指定但加载/推理失败会返回错误（不静默回退）；
	// 默认 false：记录 Info().VADError 并回退能量分段。
	StrictVAD bool
}

// DefaultConfig 返回默认分段配置（Disabled=false；需调用方按需设置 VADModelPath）。
func DefaultConfig() Config {
	return Config{
		MaxSegmentSeconds:   defaultMaxSegmentSeconds,
		VADThreshold:        defaultVADThreshold,
		MergeGapSeconds:     defaultMergeGapSeconds,
		PadSeconds:          defaultPadSeconds,
		SearchWindowSeconds: defaultSearchWindowSecs,
		MinSegmentSeconds:   defaultMinSegmentSeconds,
		EnergyRelThreshold:  defaultEnergyRel,
		EnergyAbsFloor:      defaultEnergyAbsFloor,
	}
}

// normalizeConfig 填充零值默认并校验范围。
func normalizeConfig(c Config) (Config, error) {
	d := DefaultConfig()
	if c.MaxSegmentSeconds == 0 {
		c.MaxSegmentSeconds = d.MaxSegmentSeconds
	}
	if c.VADThreshold == 0 {
		c.VADThreshold = d.VADThreshold
	}
	if c.MergeGapSeconds == 0 {
		c.MergeGapSeconds = d.MergeGapSeconds
	}
	if c.PadSeconds == 0 {
		c.PadSeconds = d.PadSeconds
	}
	if c.SearchWindowSeconds == 0 {
		c.SearchWindowSeconds = d.SearchWindowSeconds
	}
	if c.MinSegmentSeconds == 0 {
		c.MinSegmentSeconds = d.MinSegmentSeconds
	}
	if c.EnergyRelThreshold == 0 {
		c.EnergyRelThreshold = d.EnergyRelThreshold
	}
	if c.EnergyAbsFloor == 0 {
		c.EnergyAbsFloor = d.EnergyAbsFloor
	}
	if c.MaxSegmentSeconds < 2 || c.MaxSegmentSeconds > 15 {
		return c, fmt.Errorf("vad: MaxSegmentSeconds=%v out of range [2, 15]", c.MaxSegmentSeconds)
	}
	if c.VADThreshold <= 0 || c.VADThreshold >= 1 {
		return c, fmt.Errorf("vad: VADThreshold=%v out of range (0, 1)", c.VADThreshold)
	}
	if c.MergeGapSeconds < 0 {
		return c, fmt.Errorf("vad: MergeGapSeconds=%v must be >= 0", c.MergeGapSeconds)
	}
	if c.PadSeconds < 0 {
		return c, fmt.Errorf("vad: PadSeconds=%v must be >= 0", c.PadSeconds)
	}
	if c.SearchWindowSeconds < 0 {
		return c, fmt.Errorf("vad: SearchWindowSeconds=%v must be >= 0", c.SearchWindowSeconds)
	}
	if c.MinSegmentSeconds <= 0 || c.MinSegmentSeconds >= c.MaxSegmentSeconds {
		return c, fmt.Errorf("vad: MinSegmentSeconds=%v must be in (0, MaxSegmentSeconds=%v)", c.MinSegmentSeconds, c.MaxSegmentSeconds)
	}
	if c.EnergyRelThreshold <= 0 || c.EnergyRelThreshold > 1 {
		return c, fmt.Errorf("vad: EnergyRelThreshold=%v out of range (0, 1]", c.EnergyRelThreshold)
	}
	if c.EnergyAbsFloor < 0 {
		return c, fmt.Errorf("vad: EnergyAbsFloor=%v must be >= 0", c.EnergyAbsFloor)
	}
	if c.StrictVAD && c.VADModelPath == "" && !c.Disabled {
		return c, errors.New("vad: StrictVAD=true requires VADModelPath")
	}
	return c, nil
}

// Segment 是一条分段结果：样本下标半开区间 [Start, End)，单位样本（16 kHz）。
type Segment struct {
	Start int
	End   int
}

// DurationSeconds 返回该段时长（秒）。
func (s Segment) DurationSeconds() float64 { return float64(s.End-s.Start) / SampleRate }

// Info 描述 Segmenter 的实际运行模式（供日志/health/测试）。
type Info struct {
	Disabled          bool    `json:"disabled"`
	Mode              string  `json:"mode"` // "disabled" | "silero+energy" | "energy-fallback"
	VADLoaded         bool    `json:"vad_loaded"`
	VADModelPath      string  `json:"vad_model_path,omitempty"`
	VADError          string  `json:"vad_error,omitempty"`
	MaxSegmentSeconds float64 `json:"max_segment_seconds"`
}

// Segmenter 是可复用的分段器：加载一次 VAD 模型，Split 可多次调用。
// Split 内部用互斥锁串行化 ONNX/VAD 调用（Session 非并发安全）；并发调用安全但排队。
type Segmenter struct {
	cfg      Config
	mode     string
	disabled bool

	mu      sync.Mutex
	vad     *sileroVAD
	vadPath string
	vadErr  error
}

// NewSegmenter 校验配置并在需要时加载 Silero VAD 模型。
//   - Disabled=true：不加载模型，Split 总是返回单段；
//   - VADModelPath 为空：仅能量分段（Mode="energy-fallback"）；
//   - VADModelPath 有效：Silero + 能量回退（Mode="silero+energy"）；
//   - VADModelPath 加载失败：默认回退能量并记录 Info().VADError；StrictVAD=true 时返回错误。
func NewSegmenter(cfg Config) (*Segmenter, error) {
	cfg, err := normalizeConfig(cfg)
	if err != nil {
		return nil, err
	}
	s := &Segmenter{cfg: cfg, disabled: cfg.Disabled, vadPath: cfg.VADModelPath}
	if cfg.Disabled {
		s.mode = "disabled"
		return s, nil
	}
	s.mode = "energy-fallback"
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

// Info 返回当前运行模式与 VAD 加载状态。
func (s *Segmenter) Info() Info {
	if s == nil {
		return Info{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	info := Info{
		Disabled:          s.disabled,
		Mode:              s.mode,
		VADLoaded:         s.vad != nil,
		VADModelPath:      s.vadPath,
		MaxSegmentSeconds: s.cfg.MaxSegmentSeconds,
	}
	if s.vadErr != nil {
		info.VADError = s.vadErr.Error()
	}
	return info
}

// DiscoverModelPath 在 SenseVoice 模型目录的常见相对位置寻找 silero_vad.onnx：
//   - <dir>/vad/silero_vad.onnx
//   - <dir>/silero_vad.onnx
//   - <dir 的父目录>/vad/silero_vad.onnx
//   - <dir 的父目录>/silero_vad.onnx
//
// 例如本机布局：sensevoiceDir=.../sensevoice/sherpa-onnx-sense-voice-...，
// VAD 在 .../sensevoice/vad/silero_vad.onnx（父目录/vad）。未找到返回 ""。
func DiscoverModelPath(sensevoiceDir string) string {
	dir := strings.TrimSpace(sensevoiceDir)
	if dir == "" {
		return ""
	}
	dir = filepath.Clean(dir)
	parent := filepath.Dir(dir)
	candidates := []string{
		filepath.Join(dir, "vad", "silero_vad.onnx"),
		filepath.Join(dir, "silero_vad.onnx"),
		filepath.Join(parent, "vad", "silero_vad.onnx"),
		filepath.Join(parent, "silero_vad.onnx"),
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// Split 把 16 kHz 单声道 float32 PCM 切成若干段（样本下标，有序、不重叠）。
//
//   - 空音频：返回 nil；
//   - Disabled 或 len(pcm) ≤ MaxSegmentSeconds*16000：返回单段 [0,len)（不跑 VAD、不裁剪）；
//   - 长音频：检测语音岛（Silero 概率 > VADThreshold；失败/全无语音但非静音时用能量回退），
//     合并停顿 ≤ MergeGapSeconds 的相邻语音帧，前后加 PadSeconds，再按 MaxSegmentSeconds
//     均衡切分（切点取搜索窗内概率/能量最低的帧）；纯静音/无活动帧返回空切片（不调用 ASR）。
//
// 返回的段保证：0 ≤ Start < End ≤ len(pcm)，End-Start ≤ MaxSegmentSeconds*16000，按 Start 升序、
// 互不重叠；长静音区间可能被跳过（不包含在段内），因此不保证覆盖整段音频。
func (s *Segmenter) Split(pcm []float32) ([]Segment, error) {
	if s == nil {
		return nil, errors.New("vad: nil segmenter")
	}
	n := len(pcm)
	if n == 0 {
		return nil, nil
	}
	if s.disabled {
		return []Segment{{Start: 0, End: n}}, nil
	}
	maxSamples := int(math.Round(s.cfg.MaxSegmentSeconds * SampleRate))
	if maxSamples < 1 {
		maxSamples = 1
	}
	if n <= maxSamples {
		return []Segment{{Start: 0, End: n}}, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.splitLong(pcm, maxSamples)
}

// splitLong 处理超过 MaxSegmentSeconds 的长音频；调用方持有 s.mu。
func (s *Segmenter) splitLong(pcm []float32, maxSamples int) ([]Segment, error) {
	rms := frameRMS(pcm)
	nFrames := len(rms)
	if nFrames == 0 {
		return nil, nil
	}

	var (
		scores []float64
		active []bool
	)
	// 1) 优先 Silero；失败/无语音但非静音时回退能量。
	if s.vad != nil {
		probs, err := s.vad.probs(pcm)
		switch {
		case err != nil:
			if s.cfg.StrictVAD {
				return nil, err
			}
			scores, active = energyAnalyze(rms, s.cfg)
		case len(probs) != nFrames:
			if s.cfg.StrictVAD {
				return nil, fmt.Errorf("vad: Silero returned %d probabilities for %d frames", len(probs), nFrames)
			}
			scores, active = energyAnalyze(rms, s.cfg)
		default:
			scores, active = sileroAnalyze(probs, rms, s.cfg)
			if !anyActive(active) && maxValue(rms) > s.cfg.EnergyAbsFloor {
				// VAD 全判静音但波形有明显能量（如纯音/异常音频）：用能量回退避免整段丢弃。
				scores, active = energyAnalyze(rms, s.cfg)
			}
		}
	} else {
		scores, active = energyAnalyze(rms, s.cfg)
	}
	if !anyActive(active) {
		// 长音频且没有任何活动帧：视为静音/无可识别内容，不调用 ASR。
		return nil, nil
	}

	// 2) 合并相邻活动帧为语音岛（停顿 ≤ MergeGapSeconds 合并）。
	gapFrames := int(math.Round(s.cfg.MergeGapSeconds / FrameSeconds))
	if gapFrames < 0 {
		gapFrames = 0
	}
	runs := activeRuns(active, gapFrames)

	// 3) 语音岛 -> 段：加 pad、避免重叠、超长按低分切点均衡切分。
	padSamples := int(math.Round(s.cfg.PadSeconds * SampleRate))
	var out []Segment
	prevEnd := 0
	for _, r := range runs {
		a := r[0]*FrameSamples - padSamples
		b := (r[1]+1)*FrameSamples + padSamples
		if a < 0 {
			a = 0
		}
		if b > len(pcm) {
			b = len(pcm)
		}
		if a < prevEnd {
			a = prevEnd
		}
		if a >= b {
			continue
		}
		segs := splitRun(a, b, scores, maxSamples, s.cfg)
		out = append(out, segs...)
		if len(segs) > 0 {
			prevEnd = segs[len(segs)-1].End
		}
	}
	return out, nil
}

// frameRMS 计算每 512 样本帧的 RMS（最后一帧不足部分按实际样本数平均）。
func frameRMS(wave []float32) []float64 {
	nFrames := (len(wave) + FrameSamples - 1) / FrameSamples
	out := make([]float64, nFrames)
	for k := 0; k < nFrames; k++ {
		start := k * FrameSamples
		end := start + FrameSamples
		if end > len(wave) {
			end = len(wave)
		}
		cnt := end - start
		if cnt <= 0 {
			continue
		}
		var sum float64
		for _, v := range wave[start:end] {
			sum += float64(v) * float64(v)
		}
		out[k] = math.Sqrt(sum / float64(cnt))
	}
	return out
}

// sileroAnalyze 用 Silero 概率判定活动帧与切分分数。分数 = 概率 + 0.05*归一化 RMS（低概率优先）。
func sileroAnalyze(probs []float32, rms []float64, cfg Config) (scores []float64, active []bool) {
	n := len(probs)
	scores = make([]float64, n)
	active = make([]bool, n)
	maxR := maxValue(rms)
	for i, p := range probs {
		active[i] = p > cfg.VADThreshold
		sc := float64(p)
		if maxR > 0 {
			sc += 0.05 * (rms[i] / maxR)
		}
		scores[i] = sc
	}
	return scores, active
}

// energyAnalyze 用自适应 RMS 阈值判定活动帧与切分分数（分数 = RMS/最大 RMS，低能量优先）。
// 阈值 = max(EnergyAbsFloor, EnergyRelThreshold * p90(rms))。
func energyAnalyze(rms []float64, cfg Config) (scores []float64, active []bool) {
	n := len(rms)
	if n == 0 {
		return nil, nil
	}
	sorted := append([]float64(nil), rms...)
	sort.Float64s(sorted)
	idx := int(math.Round(0.90 * float64(n-1)))
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		idx = n - 1
	}
	p90 := sorted[idx]
	thr := math.Max(cfg.EnergyAbsFloor, cfg.EnergyRelThreshold*p90)
	maxR := sorted[n-1]
	scores = make([]float64, n)
	active = make([]bool, n)
	for i, r := range rms {
		active[i] = r > thr
		if maxR > 0 {
			scores[i] = r / maxR
		}
	}
	return scores, active
}

// activeRuns 把活动帧合并成语音岛（[first,last] 帧，含端点）。
// 两个活动帧之间间隔的静音帧数 ≤ gapFrames 时合并；否则断开。
func activeRuns(active []bool, gapFrames int) [][2]int {
	n := len(active)
	var runs [][2]int
	i := 0
	for i < n {
		if !active[i] {
			i++
			continue
		}
		first := i
		last := i
		for {
			j := last + 1
			for j < n && !active[j] {
				j++
			}
			if j >= n {
				break
			}
			gap := j - last - 1
			if gap > gapFrames {
				break
			}
			last = j
		}
		runs = append(runs, [2]int{first, last})
		i = last + 1
	}
	return runs
}

// splitRun 把 [a,b) 切成 ≤ maxSamples 的段，切点优先选搜索窗内 scores 最低的帧边界。
// 切分采用均衡目标（每段约 remaining/ceil(remaining/max) 样本），并约束剩余部分仍可被
// nseg-1 段容纳，因此不会产生超过 maxSamples 的段或极短尾段（除非剩余本身很短）。
func splitRun(a, b int, scores []float64, maxSamples int, cfg Config) []Segment {
	if b-a <= maxSamples {
		return []Segment{{Start: a, End: b}}
	}
	minSamples := int(math.Round(cfg.MinSegmentSeconds * SampleRate))
	if minSamples < 1 {
		minSamples = 1
	}
	searchHalf := int(math.Round(cfg.SearchWindowSeconds * SampleRate / 2))
	if searchHalf < 0 {
		searchHalf = 0
	}
	var out []Segment
	cur := a
	for cur < b {
		remaining := b - cur
		if remaining <= maxSamples {
			out = append(out, Segment{Start: cur, End: b})
			break
		}
		nseg := (remaining + maxSamples - 1) / maxSamples
		if nseg < 2 {
			nseg = 2
		}
		target := remaining / nseg
		lo := target - searchHalf
		hi := target + searchHalf
		// 约束：当前段至少 need（保证剩余 ≤ (nseg-1)*max）、≥ minSamples、≤ max。
		need := remaining - (nseg-1)*maxSamples
		if lo < need {
			lo = need
		}
		if lo < minSamples {
			lo = minSamples
		}
		if hi > maxSamples {
			hi = maxSamples
		}
		if hi < lo {
			hi = lo
		}
		// 候选切点：帧边界 c=f*FrameSamples，cur+lo ≤ c ≤ cur+hi。
		fStart := (cur + lo + FrameSamples - 1) / FrameSamples
		fEnd := (cur + hi) / FrameSamples
		bestCut := -1
		bestScore := math.Inf(1)
		for f := fStart; f <= fEnd; f++ {
			c := f * FrameSamples
			if c <= cur || c > cur+maxSamples || c >= b {
				continue
			}
			sc := 1e9
			if f >= 0 && f < len(scores) {
				sc = scores[f]
			}
			if sc < bestScore {
				bestScore = sc
				bestCut = c
			}
		}
		if bestCut < 0 {
			bestCut = cur + target
			if bestCut > cur+maxSamples {
				bestCut = cur + maxSamples
			}
			if bestCut <= cur {
				bestCut = cur + remaining/2
			}
			if bestCut <= cur {
				bestCut = cur + 1
			}
			if bestCut > b {
				bestCut = b
			}
		}
		// 防御性夹取。
		if bestCut <= cur {
			bestCut = cur + 1
		}
		if bestCut > cur+maxSamples {
			bestCut = cur + maxSamples
		}
		if bestCut > b {
			bestCut = b
		}
		out = append(out, Segment{Start: cur, End: bestCut})
		cur = bestCut
	}
	return out
}

func anyActive(active []bool) bool {
	for _, a := range active {
		if a {
			return true
		}
	}
	return false
}

func maxValue(v []float64) float64 {
	m := 0.0
	for _, x := range v {
		if x > m {
			m = x
		}
	}
	return m
}
