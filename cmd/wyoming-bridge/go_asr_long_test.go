package main

import (
	"bufio"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// bridgeLongPhrase 是 13.6 s / 42 s（3×13.6 s）测试音频的标准文本（整段基线与分段一致）。
const bridgeLongPhrase = "人工智能语音合成技术近年来发展迅速已经广泛应用于智能客服车载导航和有声读物等场景本次测试用于评估在低功耗处理器上的实时合成与识别性能"

// boolPtrForTest 返回 v 的指针。
func boolPtrForTest(v bool) *bool { return &v }

// logLongSmokeRSS 记录进程 VmHWM（kB→MB），便于在 README/汇报中给出真实峰值内存。
func logLongSmokeRSS(t *testing.T) {
	t.Helper()
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "VmHWM:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseInt(fields[1], 10, 64); err == nil {
					t.Logf("process peak RSS (VmHWM): %.1f MB", float64(kb)/1024)
				}
			}
			return
		}
	}
}

// TestBuildGoVADConfig 验证桥接层分段配置：默认开启 10 s、自动发现 VAD（VAD 缺失时路径为空
// → 由 vad.Segmenter 回退能量分段）、显式 VAD 路径优先、-asr-vad=false 关闭、段长覆盖生效。
func TestBuildGoVADConfig(t *testing.T) {
	root := t.TempDir()
	sv := filepath.Join(root, "sherpa-onnx-sense-voice")
	if err := os.MkdirAll(sv, 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := buildGoVADConfig(sv, goBackendOptions{})
	if cfg.Disabled || cfg.MaxSegmentSeconds != 10.0 || cfg.VADModelPath != "" {
		t.Errorf("defaults = disabled:%v max:%v model:%q, want enabled/10/empty", cfg.Disabled, cfg.MaxSegmentSeconds, cfg.VADModelPath)
	}

	// 父目录/vad/silero_vad.onnx 自动发现（本机 work/models/sensevoice 布局）。
	discovered := filepath.Join(root, "vad", "silero_vad.onnx")
	if err := os.MkdirAll(filepath.Dir(discovered), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(discovered, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg = buildGoVADConfig(sv, goBackendOptions{})
	if cfg.VADModelPath != discovered {
		t.Errorf("auto VAD = %q, want %q", cfg.VADModelPath, discovered)
	}

	// 显式 VAD 路径优先于自动发现。
	cfg = buildGoVADConfig(sv, goBackendOptions{VADModelPath: "/x/y.onnx"})
	if cfg.VADModelPath != "/x/y.onnx" {
		t.Errorf("explicit VAD = %q, want /x/y.onnx", cfg.VADModelPath)
	}

	// 显式关闭：Disabled=true，不查找 VAD。
	cfg = buildGoVADConfig(sv, goBackendOptions{VADEnabled: boolPtrForTest(false)})
	if !cfg.Disabled || cfg.VADModelPath != "" || cfg.MaxSegmentSeconds != 10.0 {
		t.Errorf("disabled = %+v, want Disabled=true, no VAD path, max 10", cfg)
	}

	// 显式开启 + 段长覆盖。
	cfg = buildGoVADConfig(sv, goBackendOptions{VADEnabled: boolPtrForTest(true), VADMaxSeconds: 8})
	if cfg.Disabled || cfg.MaxSegmentSeconds != 8 || cfg.VADModelPath != discovered {
		t.Errorf("enabled/8 = %+v", cfg)
	}

	// 非 0 非法段长透传，交由 vad.NewSegmenter 报错（configureGoBackends 会包装返回）。
	cfg = buildGoVADConfig(sv, goBackendOptions{VADMaxSeconds: -1})
	if cfg.MaxSegmentSeconds != -1 {
		t.Errorf("negative max = %v, want -1 passed through for validation", cfg.MaxSegmentSeconds)
	}
}

// TestGoASRLongSmoke 是门控的真实长音频 go ASR 烟测（默认 Skip；不要与其它大任务并行）。
//
// 运行（int8 + 独立进程 + GOMEMLIMIT；42 s 分段后本机峰值约 3.0 GB，整段约 9.8 GB）：
//
//	BRIDGE_GO_LONG_SMOKE=1 GOMEMLIMIT=3GiB \
//	SENSEVOICE_SMOKE_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
//	SENSEVOICE_LONG_WAV=/root/n150/work/models/sensevoice/audios/long_3x13s_42s.wav \
//	go test ./cmd/wyoming-bridge -run '^TestGoASRLongSmoke$' -v -count=1 -timeout 10m
//
// 断言：经 bridge 的 transcribeGo（Wyoming/Web UI 都走它）对 42 s/13.6 s 音频输出与整段基线
// 一致的文本；每段 ≤10 s（记录分段模式与 VmHWM）。可用 SENSEVOICE_LONG_MODEL=fp32 但本机
// 不应跑 fp32 42 s 整段/分段峰值接近 5 GB，默认 int8。
func TestGoASRLongSmoke(t *testing.T) {
	if os.Getenv("BRIDGE_GO_LONG_SMOKE") != "1" {
		t.Skip("set BRIDGE_GO_LONG_SMOKE=1 (int8 + GOMEMLIMIT, serial) to run real long-audio go ASR smoke")
	}
	dir := strings.TrimSpace(os.Getenv("SENSEVOICE_SMOKE_DIR"))
	if dir == "" {
		dir = strings.TrimSpace(os.Getenv("SENSEVOICE_MODEL_DIR"))
	}
	if dir == "" {
		dir = "/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
	}
	modelSel := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_MODEL"))
	if modelSel == "" {
		modelSel = "int8"
	}
	modelFile := "model.onnx"
	if strings.Contains(strings.ToLower(modelSel), "int8") {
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
	raw, err := os.ReadFile(audioPath)
	if err != nil {
		t.Fatalf("read %q: %v", audioPath, err)
	}
	wav, err := parseWAV(raw)
	if err != nil {
		t.Fatalf("parse %q: %v", audioPath, err)
	}
	if wav.Format.Rate != 16000 || wav.Format.Width != 2 || wav.Format.Channels != 1 {
		t.Fatalf("%s format = %+v, need 16k/mono/16-bit", audioPath, wav.Format)
	}
	durSec := float64(len(wav.PCM)/2) / 16000.0
	if durSec <= 10 {
		t.Skipf("%s is %.2fs (<=10s); use a long audio", audioPath, durSec)
	}

	opts := goBackendOptions{VADEnabled: boolPtrForTest(true), VADMaxSeconds: 10.0}
	if v := strings.TrimSpace(os.Getenv("SENSEVOICE_LONG_MAX_SECONDS")); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			t.Fatalf("SENSEVOICE_LONG_MAX_SECONDS=%q: %v", v, err)
		}
		opts.VADMaxSeconds = f
	}
	if v := strings.TrimSpace(os.Getenv("SILERO_VAD_MODEL")); v != "" {
		opts.VADModelPath = v
	}

	b := makeBridge("http://127.0.0.1:1/v1/audio/transcriptions", "sensevoice",
		"http://127.0.0.1:1/v1/audio/speech", "melotts", "zh_CN", testSettings(t))
	tLoad := time.Now()
	if err := configureGoBackends(b, "http", "go", "", dir, modelSel, opts); err != nil {
		t.Fatalf("configure go ASR: %v", err)
	}
	loadDur := time.Since(tLoad)
	if b.goState == nil || b.goState.asr == nil || b.goState.asrLong == nil || b.goState.tts != nil {
		t.Fatalf("go ASR state = %+v", b.goState)
	}
	info := b.goState.asrLong.SegmentationInfo()
	t.Logf("audio=%s dur=%.2fs model=%s load=%.3fs", audioPath, durSec, b.goState.asr.ModelFormat(), loadDur.Seconds())
	t.Logf("segmentation: max=%.1fs mode=%s vad_loaded=%v vad_model=%q vad_err=%q", info.MaxSegmentSeconds, info.Mode, info.VADLoaded, info.VADModelPath, info.VADError)

	t0 := time.Now()
	text, err := b.transcribeGo(wav.PCM, wav.Format)
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("transcribeGo: %v", err)
	}
	t.Logf("transcribeGo: %.3fs rtf=%.3f text_len=%d text=%q", dur.Seconds(), dur.Seconds()/durSec, len([]rune(text)), text)
	logLongSmokeRSS(t)

	base := filepath.Base(audioPath)
	switch base {
	case "long_3x13s_42s.wav":
		if want := strings.Repeat(bridgeLongPhrase, 3); text != want {
			t.Errorf("text mismatch vs whole-audio baseline:\n got: %q\nwant: %q", text, want)
		}
	case "n150_sample_tts_fp32.wav", "n150_asr_in_fp32.wav":
		if text != bridgeLongPhrase {
			t.Errorf("text = %q, want %q", text, bridgeLongPhrase)
		}
	default:
		if strings.TrimSpace(text) == "" {
			t.Errorf("text is empty")
		}
	}
}
