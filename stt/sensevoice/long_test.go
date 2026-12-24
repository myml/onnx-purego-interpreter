package sensevoice

import (
	"bufio"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice/internal/wav"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

// ---------------------------------------------------------------------------
// 不加载模型的单元测试（fake 单段识别器 + 能量分段）
// ---------------------------------------------------------------------------

// fakeSegTranscriber 记录每次调用的 PCM 与选项，并可注入结果/错误。
type fakeSegTranscriber struct {
	mu     sync.Mutex
	calls  [][]float32
	opts   [][]TranscribeOptions
	resFn  func(call int, pcm []float32) Result
	errOn  int // 1-based 调用序号；0 表示不报错
	errVal error
}

func (f *fakeSegTranscriber) Transcribe(pcm []float32, opts ...TranscribeOptions) (Result, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, append([]float32(nil), pcm...))
	f.opts = append(f.opts, append([]TranscribeOptions(nil), opts...))
	n := len(f.calls)
	if f.errOn == n {
		if f.errVal != nil {
			return Result{}, f.errVal
		}
		return Result{}, fmt.Errorf("fake failure on call %d", n)
	}
	if f.resFn != nil {
		r := f.resFn(n, pcm)
		if len(opts) > 0 {
			r.ITN = opts[len(opts)-1].ITN
		}
		return r, nil
	}
	return Result{Text: fmt.Sprintf("段%d", n), Language: "zh", Emotion: "NEUTRAL", Event: "Speech"}, nil
}

func (f *fakeSegTranscriber) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

// newTestLongTranscriber 用能量分段器（不加载 VAD 模型）构造 LongTranscriber。
func newTestLongTranscriber(t *testing.T, fake *fakeSegTranscriber, cfg vad.Config) *LongTranscriber {
	t.Helper()
	seg, err := vad.NewSegmenter(cfg)
	if err != nil {
		t.Fatalf("vad.NewSegmenter: %v", err)
	}
	return &LongTranscriber{rec: fake, seg: seg, cfg: cfg}
}

// fakeShortResult 是 2 s 测试用的固定结果。
func fakeShortResult() Result {
	return Result{
		Text:       "开饭时间",
		Language:   "zh",
		Emotion:    "NEUTRAL",
		Event:      "Speech",
		ITN:        false,
		Tokens:     []string{"开", "饭", "时", "间"},
		Timestamps: []float64{0.1, 0.2, 0.3, 0.4},
	}
}

// TestLongTranscriberShortBypass 验证短音频（≤10 s）原样单段：只调用一次识别器、传入完整 PCM，
// 结果与直接调用一致（Text/Tokens/Timestamps/标签/ITN），并带 1 个 [0,len) 段明细。
func TestLongTranscriberShortBypass(t *testing.T) {
	want := fakeShortResult()
	fake := &fakeSegTranscriber{resFn: func(int, []float32) Result { return want }}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())

	pcm := make([]float32, 2*SampleRate) // 2 s（含静音/语音都无所谓：短音频不裁剪）
	for i := range pcm {
		pcm[i] = float32(i%100) / 500.0
	}
	res, err := lt.Transcribe(pcm)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if got := fake.callCount(); got != 1 {
		t.Fatalf("recognizer calls = %d, want 1", got)
	}
	fake.mu.Lock()
	callLen := len(fake.calls[0])
	fake.mu.Unlock()
	if callLen != len(pcm) {
		t.Errorf("recognizer PCM len = %d, want full %d (short audio must not be trimmed)", callLen, len(pcm))
	}
	if res.Segmented {
		t.Errorf("Segmented = true, want false for short audio")
	}
	if len(res.Segments) != 1 || res.Segments[0].Start != 0 || res.Segments[0].End != len(pcm) {
		t.Errorf("Segments = %+v, want one [0,%d)", res.Segments, len(pcm))
	}
	// 聚合结果必须与直接调用一致。
	if res.Text != want.Text || res.Language != want.Language || res.Emotion != want.Emotion || res.Event != want.Event || res.ITN != want.ITN {
		t.Errorf("aggregate result = %+v, want %+v", res.Result, want)
	}
	if len(res.Tokens) != len(want.Tokens) || len(res.Timestamps) != len(want.Timestamps) {
		t.Fatalf("tokens/timestamps len = %d/%d, want %d/%d", len(res.Tokens), len(res.Timestamps), len(want.Tokens), len(want.Timestamps))
	}
	for i := range want.Tokens {
		if res.Tokens[i] != want.Tokens[i] {
			t.Errorf("Tokens[%d] = %q, want %q", i, res.Tokens[i], want.Tokens[i])
		}
	}
	for i := range want.Timestamps {
		if res.Timestamps[i] != want.Timestamps[i] {
			t.Errorf("Timestamps[%d] = %v, want %v", i, res.Timestamps[i], want.Timestamps[i])
		}
	}
}

// TestLongTranscriberDisabled 验证 Disabled=true 时长音频也整段单次识别（恢复旧行为）。
func TestLongTranscriberDisabled(t *testing.T) {
	cfg := vad.DefaultConfig()
	cfg.Disabled = true
	fake := &fakeSegTranscriber{resFn: func(int, []float32) Result { return fakeShortResult() }}
	lt := newTestLongTranscriber(t, fake, cfg)
	long := make([]float32, 25*SampleRate)
	res, err := lt.Transcribe(long)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if got := fake.callCount(); got != 1 {
		t.Fatalf("recognizer calls = %d, want 1", got)
	}
	fake.mu.Lock()
	callLen := len(fake.calls[0])
	fake.mu.Unlock()
	if callLen != len(long) {
		t.Errorf("recognizer PCM len = %d, want full %d", callLen, len(long))
	}
	if res.Segmented || len(res.Segments) != 1 || res.Segments[0].Start != 0 || res.Segments[0].End != len(long) {
		t.Errorf("disabled result = segmented:%v segments:%+v", res.Segmented, res.Segments)
	}
	if res.Text != "开饭时间" {
		t.Errorf("Text = %q", res.Text)
	}
}

// sinePCMForLong 生成 16k 正弦波。
func sinePCMForLong(seconds, freq, amp float64) []float32 {
	n := int(math.Round(seconds * SampleRate))
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(amp * math.Sin(2*math.Pi*freq*float64(i)/SampleRate))
	}
	return out
}

func silencePCMForLong(seconds float64) []float32 {
	return make([]float32, int(math.Round(seconds*SampleRate)))
}

func concatPCMForLong(parts ...[]float32) []float32 {
	var out []float32
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// TestLongTranscriberSegmentsAggregate 用 25 s 合成音频（两段语音岛）验证：分段调用、文本拼接、
// Tokens/Timestamps 聚合（时间戳加段起点）、标签/ITN、每段长度上限。
func TestLongTranscriberSegmentsAggregate(t *testing.T) {
	long := concatPCMForLong(
		silencePCMForLong(1),
		sinePCMForLong(9, 300, 0.2),
		silencePCMForLong(2),
		sinePCMForLong(9, 300, 0.2),
		silencePCMForLong(4),
	)
	// 英文两段：test join 补空格；Timestamps 段内相对值 + 段起点。
	fake := &fakeSegTranscriber{resFn: func(call int, _ []float32) Result {
		if call == 1 {
			return Result{Text: "hello", Language: "en", Emotion: "NEUTRAL", Event: "Speech", Tokens: []string{" hello"}, Timestamps: []float64{0.1}}
		}
		return Result{Text: "world", Language: "en", Emotion: "HAPPY", Event: "Speech", Tokens: []string{" world"}, Timestamps: []float64{0.2}}
	}}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())
	res, err := lt.Transcribe(long, TranscribeOptions{Language: "auto", ITN: false})
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if !res.Segmented || len(res.Segments) != 2 {
		t.Fatalf("Segmented=%v segments=%d (%+v), want 2 segments", res.Segmented, len(res.Segments), res.Segments)
	}
	if got := fake.callCount(); got != 2 {
		t.Errorf("recognizer calls = %d, want 2", got)
	}
	// 每段 ≤10 s，且调用收到的 PCM 长度与段长一致。
	for i, s := range res.Segments {
		if s.DurationSeconds() > 10.0001 {
			t.Errorf("segment %d duration = %.2fs > 10s", i, s.DurationSeconds())
		}
		fake.mu.Lock()
		callLen := len(fake.calls[i])
		fake.mu.Unlock()
		if callLen != s.End-s.Start {
			t.Errorf("call %d len = %d, segment len = %d", i, callLen, s.End-s.Start)
		}
	}
	if res.Text != "hello world" {
		t.Errorf("Text = %q, want %q", res.Text, "hello world")
	}
	if res.Language != "en" || res.Emotion != "NEUTRAL" || res.Event != "Speech" || res.ITN {
		t.Errorf("tags/ITN = %q/%q/%q/%v", res.Language, res.Emotion, res.Event, res.ITN)
	}
	if len(res.Tokens) != 2 || res.Tokens[0] != " hello" || res.Tokens[1] != " world" {
		t.Errorf("Tokens = %q, want aggregated tokens", res.Tokens)
	}
	wantTS0 := float64(res.Segments[0].Start)/SampleRate + 0.1
	wantTS1 := float64(res.Segments[1].Start)/SampleRate + 0.2
	if len(res.Timestamps) != 2 || math.Abs(res.Timestamps[0]-wantTS0) > 1e-9 || math.Abs(res.Timestamps[1]-wantTS1) > 1e-9 {
		t.Errorf("Timestamps = %v, want [%v, %v]", res.Timestamps, wantTS0, wantTS1)
	}
	for i := 1; i < len(res.Segments); i++ {
		if res.Segments[i].Start < res.Segments[i-1].End {
			t.Errorf("segments overlap: %+v", res.Segments)
		}
	}

	// 中文两段：直接拼接、不补空格；ITN 选项透传。
	zhLong := concatPCMForLong(silencePCMForLong(1), sinePCMForLong(9, 300, 0.2), silencePCMForLong(2), sinePCMForLong(9, 300, 0.2), silencePCMForLong(4))
	fake2 := &fakeSegTranscriber{resFn: func(call int, _ []float32) Result {
		if call == 1 {
			return Result{Text: "开饭时间早上九点", Language: "zh", Tokens: []string{"开", "饭", "时", "间", "早", "上", "九", "点"}, Timestamps: []float64{0, 0.06, 0.12, 0.18, 0.24, 0.3, 0.36, 0.42}}
		}
		return Result{Text: "至下午五点", Language: "zh", Tokens: []string{"至", "下", "午", "五", "点"}, Timestamps: []float64{0, 0.06, 0.12, 0.18, 0.24}}
	}}
	lt2 := newTestLongTranscriber(t, fake2, vad.DefaultConfig())
	res2, err := lt2.Transcribe(zhLong, TranscribeOptions{Language: "auto", ITN: true})
	if err != nil {
		t.Fatalf("zh Transcribe: %v", err)
	}
	if res2.Text != "开饭时间早上九点至下午五点" {
		t.Errorf("zh Text = %q, want %q", res2.Text, "开饭时间早上九点至下午五点")
	}
	if !res2.ITN {
		t.Errorf("ITN = false, want true (option must propagate to segments and aggregate)")
	}
	if len(res2.Tokens) != 13 || len(res2.Timestamps) != 13 {
		t.Errorf("zh tokens/timestamps = %d/%d, want 13/13", len(res2.Tokens), len(res2.Timestamps))
	}
	fake2.mu.Lock()
	if len(fake2.opts) != 2 || len(fake2.opts[0]) != 1 || fake2.opts[0][0].ITN != true || fake2.opts[0][0].Language != "auto" {
		t.Errorf("options not propagated to recognizer: %+v", fake2.opts)
	}
	fake2.mu.Unlock()
}

// TestLongTranscriberAllSilence 验证长音频全静音：不调用识别器、返回空文本（ITN 反映选项）。
func TestLongTranscriberAllSilence(t *testing.T) {
	fake := &fakeSegTranscriber{}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())
	res, err := lt.Transcribe(make([]float32, 20*SampleRate))
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	if got := fake.callCount(); got != 0 {
		t.Errorf("recognizer calls = %d, want 0 for all-silence long audio", got)
	}
	if res.Text != "" || res.Segmented || len(res.Segments) != 0 || res.ITN {
		t.Errorf("silence result = %+v", res)
	}
	res, err = lt.Transcribe(make([]float32, 20*SampleRate), TranscribeOptions{ITN: true})
	if err != nil {
		t.Fatalf("Transcribe(ITN): %v", err)
	}
	if res.Text != "" || !res.ITN {
		t.Errorf("silence ITN result = %+v, want empty text + ITN=true", res)
	}
}

// TestLongTranscriberSegmentError 验证某段失败时返回带段下标/区间的错误，不静默丢弃。
func TestLongTranscriberSegmentError(t *testing.T) {
	long := concatPCMForLong(silencePCMForLong(1), sinePCMForLong(9, 300, 0.2), silencePCMForLong(2), sinePCMForLong(9, 300, 0.2), silencePCMForLong(4))
	fake := &fakeSegTranscriber{errOn: 2, errVal: fmt.Errorf("boom")}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())
	_, err := lt.Transcribe(long)
	if err == nil {
		t.Fatalf("expected error")
	}
	if !strings.Contains(err.Error(), "segment 1") || !strings.Contains(err.Error(), "boom") {
		t.Errorf("error = %v, want mention segment 1 and boom", err)
	}
	if got := fake.callCount(); got != 2 {
		t.Errorf("recognizer calls = %d, want 2 (first ok, second failed)", got)
	}
}

// TestLongTranscriberEmptyAudio 验证空音频保持 ErrEmptyAudio（不能被当作长静音返回空文本）。
func TestLongTranscriberEmptyAudio(t *testing.T) {
	fake := &fakeSegTranscriber{errOn: 1, errVal: ErrEmptyAudio}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())
	if _, err := lt.Transcribe(nil); !errors.Is(err, ErrEmptyAudio) {
		t.Errorf("Transcribe(nil) err = %v, want ErrEmptyAudio", err)
	}
	if _, err := lt.TranscribeInt16(nil); !errors.Is(err, ErrEmptyAudio) {
		t.Errorf("TranscribeInt16(nil) err = %v, want ErrEmptyAudio", err)
	}
	if got := fake.callCount(); got != 2 {
		t.Errorf("recognizer calls = %d, want 2 (delegate empty audio)", got)
	}
}

// TestLongTranscriberInt16 验证 int16 便捷入口的转换与短音频单段行为。
func TestLongTranscriberInt16(t *testing.T) {
	fake := &fakeSegTranscriber{resFn: func(int, []float32) Result { return fakeShortResult() }}
	lt := newTestLongTranscriber(t, fake, vad.DefaultConfig())
	pcm16 := make([]int16, 2*SampleRate)
	for i := range pcm16 {
		pcm16[i] = int16((i % 2) * 16384) // 0 或 16384 = 0.5
	}
	res, err := lt.TranscribeInt16(pcm16)
	if err != nil {
		t.Fatalf("TranscribeInt16: %v", err)
	}
	if res.Text != "开饭时间" || res.Segmented {
		t.Errorf("result = %+v", res)
	}
	fake.mu.Lock()
	defer fake.mu.Unlock()
	if len(fake.calls) != 1 || len(fake.calls[0]) != len(pcm16) {
		t.Fatalf("calls = %d len0=%d, want 1 call len %d", len(fake.calls), func() int {
			if len(fake.calls) == 0 {
				return -1
			}
			return len(fake.calls[0])
		}(), len(pcm16))
	}
	if fake.calls[0][1] != 0.5 {
		t.Errorf("converted pcm[1] = %v, want 0.5", fake.calls[0][1])
	}
}

// TestJoinSegmentTexts 覆盖中/英/韩/日/混合文本的分段拼接规则。
func TestJoinSegmentTexts(t *testing.T) {
	cases := []struct {
		name  string
		parts []string
		want  string
	}{
		{"zh direct", []string{"开饭时间", "早上九点", "至下午五点"}, "开饭时间早上九点至下午五点"},
		{"zh punctuation", []string{"开饭时间早上九点至下午五点", "。"}, "开饭时间早上九点至下午五点。"},
		{"en words", []string{"hello", "world"}, "hello world"},
		{"en three", []string{"alpha", "beta", "gamma"}, "alpha beta gamma"},
		{"en after period", []string{"hello.", "world"}, "hello. world"},
		{"en after comma", []string{"one,", "two"}, "one, two"},
		{"trim and skip empty", []string{"  hello ", "", "  ", "world "}, "hello world"},
		{"korean spaces", []string{"안녕", "하세요"}, "안녕 하세요"},
		{"zh + latin no forced space", []string{"我用", "iPhone"}, "我用iPhone"},
		{"digits + zh no space", []string{"9", "点"}, "9点"},
		{"zh + digit no space", []string{"共", "9"}, "共9"},
		{"latin + han no forced space", []string{"iPhone", "手机"}, "iPhone手机"},
		{"single part", []string{"  hello  "}, "hello"},
		{"all empty", []string{"", "  "}, ""},
		{"zh + en next segment", []string{"你好。", "The"}, "你好。The"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := joinSegmentTexts(tc.parts); got != tc.want {
				t.Errorf("joinSegmentTexts(%q) = %q, want %q", tc.parts, got, tc.want)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// 真实长音频（门控；建议 int8 + GOMEMLIMIT；不要与其它大任务并行）
// ---------------------------------------------------------------------------

// procStatusKBLong 读取 /proc/self/status 字段（kB）；失败返回 -1。
func procStatusKBLong(key string) int {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return -1
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, key+":") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if v, err := strconv.Atoi(fields[1]); err == nil {
					return v
				}
			}
		}
	}
	return -1
}

// constLongPhrase 是 n150_sample_tts_fp32.wav / long_3x13s_42s.wav 的标准文本（int8/fp32 整段一致）。
const constLongPhrase = "人工智能语音合成技术近年来发展迅速已经广泛应用于智能客服车载导航和有声读物等场景本次测试用于评估在低功耗处理器上的实时合成与识别性能"

// TestLongAudioReal 是门控的真实长音频测试（默认 Skip）。
//
// 运行（必须使用独立进程 + GOMEMLIMIT；建议 int8；不要跑 fp32 42 s 整段）：
//
//	SENSEVOICE_LONG=1 GOMEMLIMIT=4GiB \
//	SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
//	SENSEVOICE_LONG_MODEL=int8 \
//	go test ./stt/sensevoice -run '^TestLongAudioReal$' -v -count=1 -timeout 10m
//
// 可选环境变量：
//   - SENSEVOICE_LONG_WAV：音频路径（默认自动选 audios/long_3x13s_42s.wav，其次 audios/n150_sample_tts_fp32.wav）
//   - SENSEVOICE_LONG_MAX_SECONDS：单段上限（默认 10）
//   - SENSEVOICE_LONG_MAX_RSS_MB：若设置，断言进程 VmHWM ≤ 该值（例如 3072 验证 int8 <3GB）
//   - SILERO_VAD_MODEL：VAD 模型；空则自动 DiscoverModelPath（找不到则自动用能量回退，日志会显示）
//   - SENSEVOICE_LONG_EXPECT：自定义期望文本（默认按音频文件名断言标准文案）
//
// 断言：每段 ≤ MaxSegmentSeconds；文本与整段基线一致（13.6 s → 1× 标准文案；42 s → 3× 标准文案）；
// 记录分段、耗时、VmHWM（不得在 fp32 42 s 整段上跑本测试）。
func TestLongAudioReal(t *testing.T) {
	if os.Getenv("SENSEVOICE_LONG") != "1" {
		t.Skip("set SENSEVOICE_LONG=1 (and model dirs; use int8 + GOMEMLIMIT) to run real long-audio test")
	}
	dir := strings.TrimSpace(os.Getenv("SENSEVOICE_MODEL_DIR"))
	if dir == "" {
		dir = "/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
	}
	model := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_MODEL"))
	if model == "" {
		model = "int8"
	}
	modelFile := "model.onnx"
	if strings.Contains(strings.ToLower(model), "int8") {
		modelFile = "model.int8.onnx"
	}
	if _, err := os.Stat(filepath.Join(dir, modelFile)); err != nil {
		t.Skipf("model file %s not available under %s: %v", modelFile, dir, err)
	}

	audioDir := strings.TrimSpace(os.Getenv("SENSEVOICE_AUDIO_DIR"))
	if audioDir == "" {
		audioDir = "/root/n150/work/models/sensevoice/audios"
	}
	audioPath := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_WAV"))
	if audioPath == "" {
		for _, cand := range []string{
			filepath.Join(audioDir, "long_3x13s_42s.wav"),
			filepath.Join(audioDir, "n150_sample_tts_fp32.wav"),
		} {
			if _, err := os.Stat(cand); err == nil {
				audioPath = cand
				break
			}
		}
	}
	if audioPath == "" {
		t.Skipf("no long test audio under %s (set SENSEVOICE_LONG_WAV)", audioDir)
	}
	pcm, err := wav.Read(audioPath)
	if err != nil {
		t.Fatalf("read %q: %v", audioPath, err)
	}
	durSec := float64(len(pcm)) / SampleRate
	if durSec <= 10 {
		t.Skipf("audio %q is %.2fs (<=10s); use a long audio for this test", audioPath, durSec)
	}

	cfg := vad.DefaultConfig()
	cfg.VADModelPath = strings.TrimSpace(os.Getenv("SILERO_VAD_MODEL"))
	if cfg.VADModelPath == "" {
		cfg.VADModelPath = vad.DiscoverModelPath(dir)
	}
	if cfg.VADModelPath == "" {
		if p := "/root/n150/work/models/sensevoice/vad/silero_vad.onnx"; func() bool {
			st, e := os.Stat(p)
			return e == nil && !st.IsDir()
		}() {
			cfg.VADModelPath = p
		}
	}
	if v := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_MAX_SECONDS")); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			t.Fatalf("SENSEVOICE_LONG_MAX_SECONDS=%q: %v", v, err)
		}
		cfg.MaxSegmentSeconds = f
	}

	hwmBefore := procStatusKBLong("VmHWM")
	tLoad := time.Now()
	rec, err := New(dir, Options{Model: model, Language: "auto", ITN: false})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	loadDur := time.Since(tLoad)
	hwmAfterLoad := procStatusKBLong("VmHWM")

	long, err := NewLongTranscriber(rec, cfg)
	if err != nil {
		t.Fatalf("NewLongTranscriber: %v", err)
	}
	info := long.SegmentationInfo()
	t.Logf("audio=%s dur=%.2fs model=%s(%s) load=%.3fs", audioPath, durSec, model, rec.ModelFormat(), loadDur.Seconds())
	t.Logf("segmentation: mode=%s vad_loaded=%v vad_model=%s vad_err=%q max_segment=%.1fs merge_gap=%.1fs pad=%.2fs",
		info.Mode, info.VADLoaded, info.VADModelPath, info.VADError, info.MaxSegmentSeconds, cfg.MergeGapSeconds, cfg.PadSeconds)

	tRun := time.Now()
	res, err := long.Transcribe(pcm)
	runDur := time.Since(tRun)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	hwm := procStatusKBLong("VmHWM")
	maxSamples := int(math.Round(cfg.MaxSegmentSeconds * SampleRate))
	for i, seg := range res.Segments {
		if seg.End-seg.Start > maxSamples {
			t.Errorf("segment %d too long: %.2fs > max %.1fs", i, seg.DurationSeconds(), cfg.MaxSegmentSeconds)
		}
		segText := seg.Result.Text
		if r := []rune(segText); len(r) > 28 {
			segText = string(r[:28]) + "…"
		}
		t.Logf("segment %d: [%.2fs, %.2fs] len=%.2fs text(%d runes)=%q", i, float64(seg.Start)/SampleRate, float64(seg.End)/SampleRate, seg.DurationSeconds(), len([]rune(seg.Result.Text)), segText)
	}
	t.Logf("segments=%d segmented=%v run=%.3fs rtf=%.3f text_len=%d text=%q", len(res.Segments), res.Segmented, runDur.Seconds(), runDur.Seconds()/durSec, len([]rune(res.Text)), res.Text)
	t.Logf("VmHWM(kB): before=%d after_load=%d after_transcribe=%d (%.1f MB)", hwmBefore, hwmAfterLoad, hwm, float64(hwm)/1024.0)

	// 文本断言：按音频文件名对照整段基线；可用 SENSEVOICE_LONG_EXPECT 覆盖。
	base := filepath.Base(audioPath)
	want := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_EXPECT"))
	switch {
	case want != "":
		// 使用调用方给定期望。
	case base == "long_3x13s_42s.wav":
		want = strings.Repeat(constLongPhrase, 3)
	case base == "n150_sample_tts_fp32.wav", base == "n150_asr_in_fp32.wav":
		want = constLongPhrase
	}
	if want != "" {
		if res.Text != want {
			t.Errorf("Text mismatch vs whole-audio baseline:\n got: %q\nwant: %q", res.Text, want)
		}
	} else if res.Text == "" {
		t.Errorf("Text is empty")
	}

	if v := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_MAX_RSS_MB")); v != "" {
		limit, err := strconv.ParseFloat(v, 64)
		if err != nil {
			t.Fatalf("SENSEVOICE_LONG_MAX_RSS_MB=%q: %v", v, err)
		}
		if hwm > 0 && float64(hwm)/1024.0 > limit {
			t.Errorf("peak RSS VmHWM = %.1f MB exceeds limit %.1f MB", float64(hwm)/1024.0, limit)
		}
	}
}
