package main

import (
	"bufio"
	"context"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// 这两个 smoke test 需要真实模型，默认跳过；它们每次只启用一个 go 后端，避免
// 同时加载 TTS（约 0.9GB）与 ASR（int8 约 1.1GB）造成 8GB 机器内存压力。
// 运行方式见 README：BRIDGE_GO_SMOKE=1 GOMEMLIMIT=2GiB go test -run TestGoTTSSmoke ...
// 不要与其它大内存任务并发执行。

func envOrSkip(t *testing.T, gate string, keys ...string) string {
	t.Helper()
	if os.Getenv(gate) != "1" {
		t.Skipf("设置 %s=1 后运行 go 后端模型 smoke test", gate)
	}
	for _, k := range keys {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	t.Skipf("未设置 %s", strings.Join(keys, "/"))
	return ""
}

func smokeEnvOrSkip(t *testing.T, keys ...string) string {
	t.Helper()
	return envOrSkip(t, "BRIDGE_GO_SMOKE", keys...)
}

// logPeakRSS 记录当前进程 VmHWM（包含已加载模型与推理峰值），方便在 README/汇报
// 中给出真实内存数据。Linux 专用；读取失败则忽略。
func logPeakRSS(t *testing.T) {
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

func TestGoTTSSmoke(t *testing.T) {
	dir := smokeEnvOrSkip(t, "MELOTTS_SMOKE_DIR", "MELOTTS_MODEL_DIR")
	if _, err := os.Stat(filepath.Join(dir, "model.onnx")); err != nil {
		t.Skipf("MELOTTS 模型不存在: %v", err)
	}
	b := makeBridge("http://127.0.0.1:1/v1/audio/transcriptions", "sensevoice",
		"http://127.0.0.1:1/v1/audio/speech", "melotts", "zh_CN", testSettings(t))
	if err := configureGoBackends(b, "go", "http", dir, "", "sensevoice"); err != nil {
		t.Fatalf("configure go TTS: %v", err)
	}
	if b.goState == nil || b.goState.tts == nil || b.goState.asr != nil {
		t.Fatalf("go TTS state = %+v", b.goState)
	}
	logPeakRSS(t)

	// 整段 WAV 路径：文本只用极短的 "。"（L=3）；silence_scale=1.0 与 melotts e2e
	// 的确定性样本数对齐。预期 11264 samples = 22528 bytes PCM16。
	start := time.Now()
	wav, err := b.synthesizeWithOptions("。", 1.0, 1.0)
	if err != nil {
		t.Fatalf("synthesize go: %v", err)
	}
	if wav.Format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) {
		t.Fatalf("WAV format = %+v", wav.Format)
	}
	if len(wav.PCM) != 11264*2 {
		t.Fatalf("PCM bytes = %d, want %d (11264 samples)", len(wav.PCM), 11264*2)
	}
	raw, err := encodeWAV(wav.PCM, wav.Format)
	if err != nil {
		t.Fatalf("encodeWAV: %v", err)
	}
	parsed, err := parseWAV(raw)
	if err != nil {
		t.Fatalf("parseWAV: %v", err)
	}
	if len(parsed.PCM) != len(wav.PCM) || parsed.Format != wav.Format {
		t.Fatalf("WAV roundtrip mismatch: format=%+v len=%d", parsed.Format, len(parsed.PCM))
	}
	t.Logf("synthesize \"。\" (silence_scale=1.0): %d samples, %.2fs, %d WAV bytes", len(wav.PCM)/2, time.Since(start).Seconds(), len(raw))

	// 流式路径：默认 settings（speed=1.0, silence_scale=0.2），io.Pipe raw PCM16。
	start = time.Now()
	stream, err := b.openTTSStream(context.Background(), "。")
	if err != nil {
		t.Fatalf("openGoTTSStream: %v", err)
	}
	if stream.format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) {
		t.Fatalf("stream format = %+v", stream.format)
	}
	pcm, err := io.ReadAll(stream.body)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close stream: %v", err)
	}
	if len(pcm) == 0 || len(pcm)%2 != 0 {
		t.Fatalf("stream PCM length = %d, want positive even", len(pcm))
	}
	t.Logf("stream \"。\" (settings silence_scale=%.2f): %d samples, %.2fs", b.settings.Get().SilenceScale, len(pcm)/2, time.Since(start).Seconds())
	logPeakRSS(t)
}

// smokeASRPCM 读取 2 秒 16k/mono/16-bit PCM，供 ASR 单后端与双后端 smoke 共用。
func smokeASRPCM(t *testing.T, dir string) []byte {
	t.Helper()
	if _, err := os.Stat(filepath.Join(dir, "model.int8.onnx")); err != nil {
		t.Skipf("SenseVoice int8 模型不存在: %v", err)
	}
	wavPath := strings.TrimSpace(os.Getenv("SENSEVOICE_SMOKE_WAV"))
	if wavPath == "" {
		wavPath = filepath.Join(dir, "test_wavs", "zh.wav")
		if _, err := os.Stat(wavPath); err != nil {
			// 单独的 int8 目录通常没有 test_wavs；尝试同级的 fp32 目录。
			wavPath = filepath.Join(filepath.Dir(dir), "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17", "test_wavs", "zh.wav")
		}
	}
	data, err := os.ReadFile(wavPath)
	if err != nil {
		t.Skipf("读取 smoke WAV %s: %v", wavPath, err)
	}
	wav, err := parseWAV(data)
	if err != nil {
		t.Fatalf("parse %s: %v", wavPath, err)
	}
	if wav.Format.Rate != 16000 || wav.Format.Width != 2 || wav.Format.Channels != 1 {
		t.Fatalf("%s format = %+v, need 16k/mono/16-bit", wavPath, wav.Format)
	}
	// 只用前 2 秒（32000 样本），避免 5.59s 的完整音频；与 stt/sensevoice PERF 的
	// 2s int8 用例一致：auto 语种、ITN=false 时预期文本 "开饭时间"。
	const maxSamples = 2 * 16000
	pcm := wav.PCM
	if len(pcm) > maxSamples*2 {
		pcm = pcm[:maxSamples*2]
	}
	if len(pcm) < 2*16000 { // 不足 1 秒直接跳过，避免把短片段误当 smoke 基线
		t.Skipf("%s 太短: %d samples", wavPath, len(pcm)/2)
	}
	return pcm
}

func TestGoASRSmoke(t *testing.T) {
	dir := smokeEnvOrSkip(t, "SENSEVOICE_SMOKE_DIR", "SENSEVOICE_MODEL_DIR")
	pcm := smokeASRPCM(t, dir)

	b := makeBridge("http://127.0.0.1:1/v1/audio/transcriptions", "sensevoice",
		"http://127.0.0.1:1/v1/audio/speech", "melotts", "zh_CN", testSettings(t))
	start := time.Now()
	if err := configureGoBackends(b, "http", "go", "", dir, "int8"); err != nil {
		t.Fatalf("configure go ASR: %v", err)
	}
	if b.goState == nil || b.goState.asr == nil || b.goState.tts != nil {
		t.Fatalf("go ASR state = %+v", b.goState)
	}
	if got := b.goState.asr.ModelFormat(); got != "int8" {
		t.Fatalf("model format = %q, want int8", got)
	}
	loadSec := time.Since(start).Seconds()
	logPeakRSS(t)

	start = time.Now()
	text, err := b.transcribe(pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		t.Fatalf("transcribe go: %v", err)
	}
	t.Logf("ASR int8 2s %q: text=%q (load %.2fs, infer %.2fs)", dir, text, loadSec, time.Since(start).Seconds())
	if text != "开饭时间" {
		t.Errorf("ASR text = %q, want %q (int8, 2s zh.wav, auto/no-ITN)", text, "开饭时间")
	}
	// 格式不满足 16k mono 时必须明确报错，而不是静默喂给模型。
	if _, err := b.transcribe(pcm, audioFormat{Rate: 44100, Width: 2, Channels: 1}); err == nil || !strings.Contains(err.Error(), "requires 16 kHz mono") {
		t.Errorf("transcribe(44.1k) error = %v, want format error", err)
	}
	logPeakRSS(t)
}

// TestGoBothSmoke 门控的“双 go 后端联合烟测”：同一 bridge 进程同时加载 MeloTTS 与
// int8 SenseVoice，依次验证整段 TTS、流式 TTS、2s ASR。默认 Skip，避免与其它模型
// 测试/生产服务争抢 8GB 内存；运行前确认可用内存充足并设置 GOMEMLIMIT（建议 3GiB）。
func TestGoBothSmoke(t *testing.T) {
	ttsDir := envOrSkip(t, "BRIDGE_GO_BOTH_SMOKE", "MELOTTS_SMOKE_DIR", "MELOTTS_MODEL_DIR")
	asrDir := envOrSkip(t, "BRIDGE_GO_BOTH_SMOKE", "SENSEVOICE_SMOKE_DIR", "SENSEVOICE_MODEL_DIR")
	if _, err := os.Stat(filepath.Join(ttsDir, "model.onnx")); err != nil {
		t.Skipf("MELOTTS 模型不存在: %v", err)
	}
	pcm := smokeASRPCM(t, asrDir)

	b := makeBridge("http://127.0.0.1:1/v1/audio/transcriptions", "sensevoice",
		"http://127.0.0.1:1/v1/audio/speech", "melotts", "zh_CN", testSettings(t))
	start := time.Now()
	if err := configureGoBackends(b, "go", "go", ttsDir, asrDir, "int8"); err != nil {
		t.Fatalf("configure both go backends: %v", err)
	}
	if b.goState == nil || b.goState.tts == nil || b.goState.asr == nil {
		t.Fatalf("go both state = %+v", b.goState)
	}
	if got := b.goState.asr.ModelFormat(); got != "int8" {
		t.Fatalf("ASR model format = %q, want int8", got)
	}
	loadSec := time.Since(start).Seconds()

	// 1) 整段 TTS WAV 路径（"。"，silence_scale=1.0，与单后端 smoke 同样的样本数）。
	start = time.Now()
	wav, err := b.synthesizeWithOptions("。", 1.0, 1.0)
	if err != nil {
		t.Fatalf("synthesize go: %v", err)
	}
	if wav.Format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) || len(wav.PCM) != 11264*2 {
		t.Fatalf("TTS WAV format=%+v PCM=%d, want 44100/mono/16-bit, 11264 samples", wav.Format, len(wav.PCM))
	}
	ttsSynthSec := time.Since(start).Seconds()

	// 2) 流式 TTS（io.Pipe raw PCM16；默认 settings silence_scale=0.2）。
	start = time.Now()
	stream, err := b.openTTSStream(context.Background(), "。")
	if err != nil {
		t.Fatalf("openGoTTSStream: %v", err)
	}
	if stream.format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) {
		t.Fatalf("stream format = %+v", stream.format)
	}
	streamPCM, err := io.ReadAll(stream.body)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close stream: %v", err)
	}
	if len(streamPCM) == 0 || len(streamPCM)%2 != 0 {
		t.Fatalf("stream PCM length = %d, want positive even", len(streamPCM))
	}
	ttsStreamSec := time.Since(start).Seconds()

	// 3) ASR（int8，2s zh.wav，auto/no-ITN）。
	start = time.Now()
	text, err := b.transcribe(pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		t.Fatalf("transcribe go: %v", err)
	}
	asrSec := time.Since(start).Seconds()
	if text != "开饭时间" {
		t.Errorf("ASR text = %q, want %q", text, "开饭时间")
	}

	// 4) 两后端都加载后，整段验证期间再确认 ASR 仍可用（排除初始化顺序/复用问题）。
	start = time.Now()
	text2, err := b.transcribe(pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		t.Fatalf("second transcribe go: %v", err)
	}
	if text2 != "开饭时间" {
		t.Errorf("second ASR text = %q, want %q", text2, "开饭时间")
	}
	asr2Sec := time.Since(start).Seconds()

	t.Logf("both-go load=%.2fs, tts-synth=%.2fs (%d samples), tts-stream=%.2fs (%d samples), asr=%.2fs, asr2=%.2fs",
		loadSec, ttsSynthSec, len(wav.PCM)/2, ttsStreamSec, len(streamPCM)/2, asrSec, asr2Sec)
	logPeakRSS(t)
}
