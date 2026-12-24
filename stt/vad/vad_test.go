package vad

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// 合成音频与 WAV 辅助
// ---------------------------------------------------------------------------

func sinePCM(seconds, freq, amp float64) []float32 {
	n := int(math.Round(seconds * SampleRate))
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(amp * math.Sin(2*math.Pi*freq*float64(i)/SampleRate))
	}
	return out
}

func silencePCM(seconds float64) []float32 {
	return make([]float32, int(math.Round(seconds*SampleRate)))
}

// concatPCM 拼接多段 PCM。
func concatPCM(parts ...[]float32) []float32 {
	total := 0
	for _, p := range parts {
		total += len(p)
	}
	out := make([]float32, 0, total)
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// noisePCM 生成确定性的低幅伪随机噪声（用于"有能量但 VAD 可能判静音"的回退测试）。
func noisePCM(seconds float64, amp float64) []float32 {
	n := int(math.Round(seconds * SampleRate))
	out := make([]float32, n)
	state := uint32(0x12345678)
	for i := range out {
		state = state*1664525 + 1013904223
		x := float64(int32(state)) / float64(math.MaxInt32)
		out[i] = float32(amp * x)
	}
	return out
}

// checkSegmentInvariants 检查段有序、不重叠、长度不超过 maxSamples 且非空。
func checkSegmentInvariants(t *testing.T, segs []Segment, total, maxSamples int) {
	t.Helper()
	prevEnd := 0
	for i, s := range segs {
		if s.Start < 0 || s.End > total || s.Start >= s.End {
			t.Errorf("segment[%d] invalid: [%d,%d) total=%d", i, s.Start, s.End, total)
		}
		if s.Start < prevEnd {
			t.Errorf("segment[%d] overlaps/reorders: start=%d prevEnd=%d", i, s.Start, prevEnd)
		}
		if s.End-s.Start > maxSamples {
			t.Errorf("segment[%d] too long: %d samples (%.2fs) > max %d", i, s.End-s.Start, s.DurationSeconds(), maxSamples)
		}
		prevEnd = s.End
	}
}

// readWAV16kMonoForTest 读取 16k mono 16-bit WAV（仅测试用）。
func readWAV16kMonoForTest(t *testing.T, path string) []float32 {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		t.Fatalf("%s: not RIFF/WAVE", path)
	}
	pos := 12
	var rate, bits uint16
	var channels uint16
	var payload []byte
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		body := data[pos+8 : pos+8+size]
		switch id {
		case "fmt ":
			channels = binary.LittleEndian.Uint16(body[2:4])
			rate = uint16(binary.LittleEndian.Uint32(body[4:8]))
			bits = binary.LittleEndian.Uint16(body[14:16])
		case "data":
			payload = body
		}
		pos += 8 + size
		if size%2 == 1 {
			pos++
		}
	}
	if channels != 1 || rate != 16000 || bits != 16 {
		t.Fatalf("%s: format %d ch / %d Hz / %d-bit, need mono/16000/16", path, channels, rate, bits)
	}
	out := make([]float32, len(payload)/2)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(payload[i*2:i*2+2]))) / 32768.0
	}
	return out
}

// testVADModelPath 返回可用的 Silero VAD 模型路径；缺失时 Skip。
func testVADModelPath(t *testing.T) string {
	t.Helper()
	if p := strings.TrimSpace(os.Getenv("SILERO_VAD_MODEL")); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
		t.Skipf("SILERO_VAD_MODEL=%q not readable", p)
	}
	dir := strings.TrimSpace(os.Getenv("SENSEVOICE_MODEL_DIR"))
	if dir == "" {
		dir = "/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
	}
	if p := DiscoverModelPath(dir); p != "" {
		return p
	}
	if p := "/root/n150/work/models/sensevoice/vad/silero_vad.onnx"; func() bool {
		st, err := os.Stat(p)
		return err == nil && !st.IsDir()
	}() {
		return p
	}
	t.Skip("Silero VAD model not available (set SILERO_VAD_MODEL or SENSEVOICE_MODEL_DIR)")
	return ""
}

// testZhWAV 返回 SenseVoice 的 zh.wav 路径；缺失时 Skip。
func testZhWAV(t *testing.T) string {
	t.Helper()
	dir := strings.TrimSpace(os.Getenv("SENSEVOICE_MODEL_DIR"))
	if dir == "" {
		dir = "/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
	}
	p := filepath.Join(dir, "test_wavs", "zh.wav")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("zh.wav not available: %v", err)
	}
	return p
}

// ---------------------------------------------------------------------------
// 配置 / 发现 / 短音频 / 关闭
// ---------------------------------------------------------------------------

func TestConfigValidation(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.MaxSegmentSeconds != 10.0 || cfg.VADThreshold != 0.5 || cfg.MergeGapSeconds != 1.0 || cfg.PadSeconds != 0.25 {
		t.Errorf("unexpected defaults: %+v", cfg)
	}
	// 零值配置应归一为默认并可创建（仅能量分段）。
	s, err := NewSegmenter(Config{})
	if err != nil {
		t.Fatalf("NewSegmenter(zero): %v", err)
	}
	info := s.Info()
	if info.Mode != "energy-fallback" || info.VADLoaded || info.Disabled || info.MaxSegmentSeconds != 10 {
		t.Errorf("zero config info = %+v", info)
	}

	bad := []struct {
		name string
		mut  func(*Config)
	}{
		{"max too small", func(c *Config) { c.MaxSegmentSeconds = 1 }},
		{"max too large", func(c *Config) { c.MaxSegmentSeconds = 16 }},
		{"threshold zero-ish invalid", func(c *Config) { c.VADThreshold = 1.5 }},
		{"threshold negative", func(c *Config) { c.VADThreshold = -0.1 }},
		{"min >= max", func(c *Config) { c.MinSegmentSeconds = 10 }},
		{"energy rel > 1", func(c *Config) { c.EnergyRelThreshold = 1.5 }},
		{"energy abs negative", func(c *Config) { c.EnergyAbsFloor = -0.1 }},
		{"strict without path", func(c *Config) { c.StrictVAD = true }},
		{"negative pad", func(c *Config) { c.PadSeconds = -0.1 }},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			c := DefaultConfig()
			tc.mut(&c)
			if _, err := NewSegmenter(c); err == nil {
				t.Errorf("expected error")
			}
		})
	}

	// StrictVAD + 缺失模型路径 → 错误；非 strict → 回退并记录错误。
	missing := filepath.Join(t.TempDir(), "no-such.onnx")
	strict := DefaultConfig()
	strict.VADModelPath = missing
	strict.StrictVAD = true
	if _, err := NewSegmenter(strict); err == nil {
		t.Errorf("StrictVAD with missing model: expected error")
	}
	fallback := DefaultConfig()
	fallback.VADModelPath = missing
	fb, err := NewSegmenter(fallback)
	if err != nil {
		t.Fatalf("non-strict missing VAD model: %v", err)
	}
	fi := fb.Info()
	if fi.Mode != "energy-fallback" || fi.VADLoaded || fi.VADError == "" {
		t.Errorf("fallback info = %+v, want energy-fallback with VADError", fi)
	}
	// 回退后仍可分段。
	long := concatPCM(sinePCM(12, 300, 0.2), silencePCM(3))
	segs, err := fb.Split(long)
	if err != nil || len(segs) == 0 {
		t.Errorf("fallback Split: segs=%v err=%v", segs, err)
	}
}

func TestDiscoverModelPath(t *testing.T) {
	root := t.TempDir()
	sv := filepath.Join(root, "sherpa-onnx-sense-voice")
	if err := os.MkdirAll(sv, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := DiscoverModelPath(sv); got != "" {
		t.Errorf("no model: got %q", got)
	}
	// 常见布局 1：<dir>/vad/silero_vad.onnx
	vadDir := filepath.Join(sv, "vad")
	if err := os.MkdirAll(vadDir, 0o755); err != nil {
		t.Fatal(err)
	}
	p1 := filepath.Join(vadDir, "silero_vad.onnx")
	if err := os.WriteFile(p1, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := DiscoverModelPath(sv); got != p1 {
		t.Errorf("got %q, want %q", got, p1)
	}
	// 布局 2：<sensevoice 目录的父目录>/vad/silero_vad.onnx（本机 work/models/sensevoice 布局）
	if err := os.Remove(p1); err != nil {
		t.Fatal(err)
	}
	parent := filepath.Join(root, "models")
	sv2 := filepath.Join(parent, "sherpa-onnx-sense-voice")
	if err := os.MkdirAll(sv2, 0o755); err != nil {
		t.Fatal(err)
	}
	p2 := filepath.Join(parent, "vad", "silero_vad.onnx")
	if err := os.MkdirAll(filepath.Dir(p2), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := DiscoverModelPath(sv2); got != p2 {
		t.Errorf("parent layout: got %q, want %q", got, p2)
	}
	if got := DiscoverModelPath(""); got != "" {
		t.Errorf("empty dir: got %q", got)
	}
}

func TestShortAudioBypassAndDisabled(t *testing.T) {
	s, err := NewSegmenter(DefaultConfig()) // 能量模式；短音频不跑 VAD/不裁剪
	if err != nil {
		t.Fatal(err)
	}
	// 2 s：原样单段。
	pcm2 := sinePCM(2, 440, 0.2)
	segs, err := s.Split(pcm2)
	if err != nil || len(segs) != 1 || segs[0] != (Segment{0, len(pcm2)}) {
		t.Errorf("2s Split = %v, %v; want single [0,%d)", segs, err, len(pcm2))
	}
	// 恰好 10 s：仍单段。
	pcm10 := sinePCM(10, 440, 0.2)
	segs, err = s.Split(pcm10)
	if err != nil || len(segs) != 1 || segs[0] != (Segment{0, len(pcm10)}) {
		t.Errorf("10s Split = %v, %v; want single full", segs, err)
	}
	// 10 s + 1 样本：超过上限 → 至少 2 段，且每段 ≤10 s。
	pcm10p := append(append([]float32(nil), pcm10...), 0.1)
	segs, err = s.Split(pcm10p)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) < 2 {
		t.Errorf("10s+1 Split = %v, want >=2 segments", segs)
	}
	checkSegmentInvariants(t, segs, len(pcm10p), 10*SampleRate)

	// 关闭：长音频也单段。
	dis := DefaultConfig()
	dis.Disabled = true
	sd, err := NewSegmenter(dis)
	if err != nil {
		t.Fatal(err)
	}
	long := sinePCM(25, 300, 0.2)
	segs, err = sd.Split(long)
	if err != nil || len(segs) != 1 || segs[0] != (Segment{0, len(long)}) {
		t.Errorf("disabled Split = %v, %v; want single full", segs, err)
	}
	if info := sd.Info(); info.Mode != "disabled" || !info.Disabled || info.VADLoaded {
		t.Errorf("disabled info = %+v", info)
	}
	// 空音频。
	if segs, err := s.Split(nil); err != nil || len(segs) != 0 {
		t.Errorf("empty Split = %v, %v; want nil/nil", segs, err)
	}
}

// ---------------------------------------------------------------------------
// 能量分段与切分
// ---------------------------------------------------------------------------

func TestEnergyLongSegmentation(t *testing.T) {
	s, err := NewSegmenter(DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	// 25 s：1 s 静音 + 9 s 语音(0.75–10.25) + 2 s 静音 + 9 s 语音(11.75–21.25) + 4 s 静音
	pcm := concatPCM(
		silencePCM(1),
		sinePCM(9, 300, 0.2),
		silencePCM(2),
		sinePCM(9, 300, 0.2),
		silencePCM(4),
	)
	segs, err := s.Split(pcm)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 2 {
		t.Fatalf("segments = %v, want 2 islands", segs)
	}
	checkSegmentInvariants(t, segs, len(pcm), 10*SampleRate)
	// 每个语音岛（含 0.25 s pad）应被覆盖；长静音跳过。
	if segs[0].Start > 1*SampleRate || segs[0].End < 10*SampleRate {
		t.Errorf("seg0 = %v (%.2f–%.2f s), want cover speech [1,10]s", segs[0], float64(segs[0].Start)/SampleRate, float64(segs[0].End)/SampleRate)
	}
	if segs[1].Start > 12*SampleRate || segs[1].End < 21*SampleRate {
		t.Errorf("seg1 = %v (%.2f–%.2f s), want cover speech [12,21]s", segs[1], float64(segs[1].Start)/SampleRate, float64(segs[1].End)/SampleRate)
	}
	// 两段都接近 0.75–10.25 / 11.75–21.25，且不含最前/最后的纯静音。
	if segs[0].Start < int(0.5*SampleRate) {
		t.Errorf("seg0 starts too early: %.2fs", float64(segs[0].Start)/SampleRate)
	}
	if segs[1].End > int(22*SampleRate) {
		t.Errorf("seg1 ends too late: %.2fs", float64(segs[1].End)/SampleRate)
	}
}

func TestEnergySplitAtLowEnergyDips(t *testing.T) {
	s, err := NewSegmenter(DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	// 22 s 语音，在 7.5 s 与 15 s 处各有 0.2 s 低能量凹陷（仍 >mergeGap 内合并 → 一个岛，需切分时选低点）。
	pcm := concatPCM(
		sinePCM(7.3, 300, 0.2), silencePCM(0.2), sinePCM(7.3, 300, 0.2), silencePCM(0.2), sinePCM(7.0, 300, 0.2),
	)
	segs, err := s.Split(pcm)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 3 {
		t.Fatalf("segments = %v, want 3 (22s / 10s)", segs)
	}
	checkSegmentInvariants(t, segs, len(pcm), 10*SampleRate)
	if len(segs) == 3 {
		c1 := float64(segs[0].End) / SampleRate
		c2 := float64(segs[1].End) / SampleRate
		if c1 < 7.0 || c1 > 8.0 {
			t.Errorf("cut1 at %.2fs, want near 7.5s dip", c1)
		}
		if c2 < 14.5 || c2 > 15.5 {
			t.Errorf("cut2 at %.2fs, want near 15.0s dip", c2)
		}
	}
}

func TestLongSilenceReturnsNoSegments(t *testing.T) {
	s, err := NewSegmenter(DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	segs, err := s.Split(silencePCM(20))
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 0 {
		t.Errorf("long silence Split = %v, want no segments (skip ASR)", segs)
	}
}

func TestSplitRunInvariants(t *testing.T) {
	cfg := DefaultConfig()
	maxSamples := int(cfg.MaxSegmentSeconds * SampleRate)
	sizes := []int{
		10*SampleRate + 1,
		int(13.6 * SampleRate),
		22 * SampleRate,
		25 * SampleRate,
		42 * SampleRate,
	}
	for _, n := range sizes {
		scores := make([]float64, (n+FrameSamples-1)/FrameSamples)
		for i := range scores {
			scores[i] = 0.5
		}
		segs := splitRun(0, n, scores, maxSamples, cfg)
		checkSegmentInvariants(t, segs, n, maxSamples)
		wantN := (n + maxSamples - 1) / maxSamples
		if len(segs) != wantN {
			t.Errorf("n=%d: got %d segments, want %d (%v)", n, len(segs), wantN, segs)
		}
		if segs[0].Start != 0 || segs[len(segs)-1].End != n {
			t.Errorf("n=%d: coverage [%d,%d], want [0,%d]", n, segs[0].Start, segs[len(segs)-1].End, n)
		}
		for i := 1; i < len(segs); i++ {
			if segs[i].Start != segs[i-1].End {
				t.Errorf("n=%d: gap/overlap between seg %d and %d: %v", n, i-1, i, segs)
			}
		}
	}
	// 低分帧应成为切点：22 s 全 0.5 分，仅在第 7.5 s 附近放一个 0.0 的帧。
	n := 22 * SampleRate
	scores := make([]float64, (n+FrameSamples-1)/FrameSamples)
	for i := range scores {
		scores[i] = 0.5
	}
	dipFrame := int(math.Round(7.5 * SampleRate / FrameSamples)) // 约 7.5 s 处的帧
	scores[dipFrame] = 0.0
	segs := splitRun(0, n, scores, maxSamples, cfg)
	if len(segs) != 3 {
		t.Fatalf("n=%d: got %d segments, want 3", n, len(segs))
	}
	cut := float64(segs[0].End) / SampleRate
	if math.Abs(cut-7.5) > 1.0 { // 均衡目标 ~7.33 s，搜索窗 ±1 s 内应选中 7.5 s 低谷
		t.Errorf("cut at %.2fs, want near 7.5s low-score frame", cut)
	}
}

func TestActiveRunsMergesGap(t *testing.T) {
	// 帧 0,1 活动；2–4 静音；5 活动：gap=3。
	active := []bool{true, true, false, false, false, true, false, true}
	// gapFrames=3：0-1 与 5 合并（gap = 5-1-1 = 3）；5 与 7 gap=1 合并 → 一个 run [0,7]。
	runs := activeRuns(active, 3)
	if len(runs) != 1 || runs[0] != [2]int{0, 7} {
		t.Errorf("gapFrames=3: runs = %v, want [[0 7]]", runs)
	}
	// gapFrames=2：0-1 与 5 不合并；5 与 7 合并 → [[0,1],[5,7]]。
	runs = activeRuns(active, 2)
	if len(runs) != 2 || runs[0] != [2]int{0, 1} || runs[1] != [2]int{5, 7} {
		t.Errorf("gapFrames=2: runs = %v, want [[0 1] [5 7]]", runs)
	}
	if runs := activeRuns([]bool{false, false}, 3); len(runs) != 0 {
		t.Errorf("all inactive: runs = %v, want none", runs)
	}
}

// ---------------------------------------------------------------------------
// 真实 Silero VAD（模型缺失自动 Skip）
// ---------------------------------------------------------------------------

// TestSileroProbabilitiesMatchORT 用 zh.wav 锁定 Silero v5 的调用协议（576 输入含 64 overlap、
// 标量 sr、state [2,1,128]），并与 ORT 1.32 CPU 的逐帧概率对照（golden 见下）。
func TestSileroProbabilitiesMatchORT(t *testing.T) {
	modelPath := testVADModelPath(t)
	zhPath := testZhWAV(t)
	zh := readWAV16kMonoForTest(t, zhPath)

	seg, err := NewSegmenter(func() Config {
		c := DefaultConfig()
		c.VADModelPath = modelPath
		return c
	}())
	if err != nil {
		t.Fatalf("NewSegmenter: %v", err)
	}
	if info := seg.Info(); !info.VADLoaded || info.Mode != "silero+energy" || info.VADError != "" {
		t.Fatalf("info = %+v, want silero+energy loaded", info)
	}
	probs, err := seg.vad.probs(zh)
	if err != nil {
		t.Fatalf("probs: %v", err)
	}
	if want := (len(zh) + FrameSamples - 1) / FrameSamples; len(probs) != want {
		t.Fatalf("probs len = %d, want %d", len(probs), want)
	}
	// ORT 1.32 CPU golden（同一模型、同协议，见 README/PERF）：
	// zh.wav first 4 frames = [0.019246, 0.020098, 0.004632, 0.004984]
	golden := []float32{0.019246, 0.020098, 0.004632, 0.004984}
	for i, want := range golden {
		if math.Abs(float64(probs[i]-want)) > 2e-4 {
			t.Errorf("probs[%d] = %.6f, want ~%.6f (ORT golden; if this fails, check sr scalar/context protocol)", i, probs[i], want)
		}
	}
	// 语音段概率应显著高于静音。
	speechMean := 0.0
	cnt := 0
	for i := 30; i < 150 && i < len(probs); i++ {
		speechMean += float64(probs[i])
		cnt++
	}
	if cnt == 0 || speechMean/float64(cnt) < 0.7 {
		t.Errorf("zh speech mean prob = %.3f, want > 0.7", speechMean/float64(max(cnt, 1)))
	}
	silProbs, err := seg.vad.probs(silencePCM(2))
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range silProbs {
		if p > 0.15 {
			t.Errorf("silence prob[%d] = %.3f, want < 0.15", i, p)
			break
		}
	}

	// 16k 音频 + 标量 sr 的选择：若误用 8k 分支，zh 会给出 ~0.96 的高概率；这里首帧应低。
	if probs[0] > 0.2 {
		t.Errorf("probs[0] = %.3f (looks like wrong branch/sr)", probs[0])
	}
}

// TestSileroSegmentationRealSpeech 验证真实 VAD 分段：3 s 静音 + zh.wav + 3 s 静音（11.59 s > 10 s），
// 应只覆盖语音区（跳过前导/尾随静音），每段 ≤10 s；纯长静音返回空段。
func TestSileroSegmentationRealSpeech(t *testing.T) {
	modelPath := testVADModelPath(t)
	zh := readWAV16kMonoForTest(t, testZhWAV(t))
	pcm := concatPCM(silencePCM(3), zh, silencePCM(3))
	if float64(len(pcm))/SampleRate <= 10 {
		t.Fatalf("test audio %.2fs must be > 10s", float64(len(pcm))/SampleRate)
	}
	cfg := DefaultConfig()
	cfg.VADModelPath = modelPath
	seg, err := NewSegmenter(cfg)
	if err != nil {
		t.Fatalf("NewSegmenter: %v", err)
	}
	segs, err := seg.Split(pcm)
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if len(segs) == 0 {
		t.Fatalf("expected speech segments, got none")
	}
	checkSegmentInvariants(t, segs, len(pcm), 10*SampleRate)
	first, last := segs[0], segs[len(segs)-1]
	// zh 语音约在 3.72–8.6 s；pad 0.25 → 段应从约 3.47 s 开始、约 8.8 s 结束。
	if s := float64(first.Start) / SampleRate; s < 2.8 || s > 4.2 {
		t.Errorf("first segment start = %.2fs, want ~3.5s (leading 3s silence excluded)", s)
	}
	if e := float64(last.End) / SampleRate; e < 8.0 || e > 9.6 {
		t.Errorf("last segment end = %.2fs, want ~8.8s (trailing 3s silence excluded)", e)
	}
	// 长音频总长 11.59 s，但语音岛 5.6 s，期望单段（≤10 s）。
	if len(segs) != 1 {
		t.Errorf("got %d segments (%v), want 1 speech island", len(segs), segs)
	}

	// 3 份 zh（20.8s 语音+静音）应被切成多段，每段 ≤10 s，文本可由调用方拼接。
	long := concatPCM(zh, silencePCM(0.5), zh, silencePCM(0.5), zh, silencePCM(0.5))
	segs, err = seg.Split(long)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) < 2 {
		t.Errorf("3x zh Split = %v, want multiple segments", segs)
	}
	checkSegmentInvariants(t, segs, len(long), 10*SampleRate)

	// 纯长静音：无段。
	segs, err = seg.Split(silencePCM(20))
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 0 {
		t.Errorf("silence Split = %v, want none", segs)
	}
}

// TestSileroEnergyFallbackOnNonSpeechNoise 验证 Silero 判为无语音但波形有能量时会回退能量分段
// （不把整段音频丢弃）。使用确定性低幅噪声（Silero 通常判为非语音）。
func TestSileroEnergyFallbackOnNonSpeechNoise(t *testing.T) {
	modelPath := testVADModelPath(t)
	cfg := DefaultConfig()
	cfg.VADModelPath = modelPath
	seg, err := NewSegmenter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	pcm := noisePCM(20, 0.1)
	segs, err := seg.Split(pcm)
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if len(segs) == 0 {
		t.Fatalf("non-silent 20s noise produced no segments (energy fallback missing?)")
	}
	checkSegmentInvariants(t, segs, len(pcm), 10*SampleRate)
	// 若 Silero 本身判其为语音，也会分段；两种情况都要求段长≤10s、非空。
}
