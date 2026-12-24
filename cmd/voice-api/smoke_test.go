package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/cmd/voice-api/internal/voicewav"
)

// TestSmokeRealBackends 是门控的真实模型接口烟测，默认 Skip。
//
// 运行（建议单独进程，配合 GOMEMLIMIT 限制内存；只跑短文本与 2 s 音频）：
//
//	VOICE_API_SMOKE=1 GOMEMLIMIT=3GiB \
//	  MELOTTS_MODEL_DIR=/root/n150/work/tts-model \
//	  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
//	  go test ./cmd/voice-api -run TestSmokeRealBackends -v -count=1 -timeout 10m
//
// 可用环境变量：
//   - VOICE_API_SMOKE_PARTS：默认 "asr,tts,stream"；可只跑某几项（如 "asr"、"asr-long" 或 "tts,stream"）。
//     "asr-long" 为长音频（默认 42s / 13.6s）经 /v1/audio/transcriptions 的分段识别烟测，较重，默认不在 parts 中。
//   - VOICE_API_SMOKE_ASR_MODEL：默认 "int8"（降低内存；可设 auto/fp32/int8）。
//   - VOICE_API_SMOKE_TTS_TEXT：默认 "。"（极短；不要改成 v00 长文本）。
//   - VOICE_API_SMOKE_WAV：ASR 测试 WAV（默认 <SENSEVOICE_MODEL_DIR>/test_wavs/zh.wav，取前 2 s）。
//   - VOICE_API_SMOKE_LONG_WAV：asr-long 测试 WAV（默认 audios/long_3x13s_42s.wav，其次 audios/n150_sample_tts_fp32.wav）。
//
// 本测试只做一次/每端点一次极短合成（本机 `。"` 约 2 s/次；含模型加载），不覆盖长音频；
// N150 上的性能/内存见包 README。
func TestSmokeRealBackends(t *testing.T) {
	if os.Getenv("VOICE_API_SMOKE") != "1" {
		t.Skip("set VOICE_API_SMOKE=1 (and model dirs) to run real-model smoke; default skipped")
	}
	parts := strings.TrimSpace(os.Getenv("VOICE_API_SMOKE_PARTS"))
	if parts == "" {
		parts = "asr,tts,stream"
	}
	wantPart := func(p string) bool {
		for _, x := range strings.Split(parts, ",") {
			if strings.TrimSpace(x) == p {
				return true
			}
		}
		return false
	}
	doASR, doTTS, doStream, doLong := wantPart("asr"), wantPart("tts"), wantPart("stream"), wantPart("asr-long")

	cfg := config{
		Listen:        "127.0.0.1:0",
		EnableTTS:     doTTS || doStream,
		EnableASR:     doASR || doLong,
		ASRModel:      "int8",
		ASRLanguage:   "auto",
		ASRITN:        false,
		VADEnabled:    true,
		VADModelPath:  strings.TrimSpace(os.Getenv("SILERO_VAD_MODEL")),
		VADMaxSeconds: 10.0,
	}
	if m := strings.TrimSpace(os.Getenv("VOICE_API_SMOKE_ASR_MODEL")); m != "" {
		cfg.ASRModel = m
	}
	if cfg.EnableTTS {
		cfg.MelottsDir = strings.TrimSpace(os.Getenv("MELOTTS_MODEL_DIR"))
		if cfg.MelottsDir == "" {
			t.Skip("MELOTTS_MODEL_DIR is required for tts/stream smoke parts")
		}
	}
	if cfg.EnableASR {
		cfg.SenseVoiceDir = strings.TrimSpace(os.Getenv("SENSEVOICE_MODEL_DIR"))
		if cfg.SenseVoiceDir == "" {
			t.Skip("SENSEVOICE_MODEL_DIR is required for asr smoke part")
		}
	}
	if err := validateConfig(&cfg); err != nil {
		t.Fatalf("validateConfig: %v", err)
	}
	ttsText := os.Getenv("VOICE_API_SMOKE_TTS_TEXT")
	if ttsText == "" {
		ttsText = "。"
	}

	a := newApp(cfg)
	a.logger = log.New(io.Discard, "", 0)
	srv := httptest.NewServer(a.routes())
	defer srv.Close()
	client := srv.Client()
	client.Timeout = 8 * time.Minute

	t.Cleanup(func() {
		t.Logf("peak RSS VmHWM = %.1f MB", float64(procStatusKBForSmoke("VmHWM"))/1024.0)
	})

	// ---- /health ----
	{
		t0 := time.Now()
		resp, err := client.Get(srv.URL + "/health")
		if err != nil {
			t.Fatalf("GET /health: %v", err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET /health status=%d body=%s", resp.StatusCode, body)
		}
		t.Logf("health (%s): %s", time.Since(t0).Round(time.Millisecond), strings.TrimSpace(string(body)))
	}

	// ---- ASR：真实 2 s 片段（zh.wav 前 32000 样本） ----
	if doASR {
		t.Run("asr-2s", func(t *testing.T) {
			wavPath := strings.TrimSpace(os.Getenv("VOICE_API_SMOKE_WAV"))
			if wavPath == "" {
				wavPath = filepath.Join(cfg.SenseVoiceDir, "test_wavs", "zh.wav")
			}
			raw, err := os.ReadFile(wavPath)
			if err != nil {
				t.Fatalf("read ASR smoke WAV %q: %v", wavPath, err)
			}
			pcm, err := voicewav.DecodeWAV16kMono(raw)
			if err != nil {
				t.Fatalf("decode %q: %v", wavPath, err)
			}
			const samples = 32000 // 2 s @ 16 kHz
			if len(pcm) < samples {
				t.Fatalf("%q has %d samples, need >= %d", wavPath, len(pcm), samples)
			}
			wav, err := voicewav.EncodeWAV16(pcm[:samples], 16000)
			if err != nil {
				t.Fatal(err)
			}
			ct, body := makeMultipartASR(t, wav, true, map[string]string{"model": "sensevoice"})
			t0 := time.Now()
			resp, err := client.Post(srv.URL+"/v1/audio/transcriptions", ct, bytes.NewReader(body))
			if err != nil {
				t.Fatalf("POST /v1/audio/transcriptions: %v", err)
			}
			respBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			dur := time.Since(t0)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("ASR status=%d body=%s", resp.StatusCode, respBody)
			}
			var out struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(respBody, &out); err != nil {
				t.Fatalf("ASR response JSON: %v; body=%s", err, respBody)
			}
			t.Logf("ASR (model=%s source=%s 2.0s, itn=false lang=auto): %.3fs rtf=%.3f text=%q", cfg.ASRModel, wavPath, dur.Seconds(), dur.Seconds()/2.0, out.Text)
			if out.Text != "开饭时间" {
				t.Errorf("ASR text = %q, want %q (2 s zh.wav slice, auto/noitn)", out.Text, "开饭时间")
			}
		})
	}

	// ---- ASR 长音频：42s / 13.6s -> 分段识别（默认 int8；需 GOMEMLIMIT；较重，仅 asr-long part） ----
	if doLong {
		t.Run("asr-long", func(t *testing.T) {
			audioDir := strings.TrimSpace(os.Getenv("SENSEVOICE_AUDIO_DIR"))
			if audioDir == "" {
				audioDir = "/root/n150/work/models/sensevoice/audios"
			}
			longPath := strings.TrimSpace(os.Getenv("VOICE_API_SMOKE_LONG_WAV"))
			if longPath == "" {
				for _, cand := range []string{
					filepath.Join(audioDir, "long_3x13s_42s.wav"),
					filepath.Join(audioDir, "n150_sample_tts_fp32.wav"),
				} {
					if _, err := os.Stat(cand); err == nil {
						longPath = cand
						break
					}
				}
			}
			if longPath == "" {
				t.Skipf("no long audio under %s (set VOICE_API_SMOKE_LONG_WAV)", audioDir)
			}
			raw, err := os.ReadFile(longPath)
			if err != nil {
				t.Fatalf("read long audio %q: %v", longPath, err)
			}
			pcm, err := voicewav.DecodeWAV16kMono(raw)
			if err != nil {
				t.Fatalf("decode %q: %v", longPath, err)
			}
			wav, err := voicewav.EncodeWAV16(pcm, 16000)
			if err != nil {
				t.Fatal(err)
			}
			durSec := float64(len(pcm)) / 16000.0
			ct, body := makeMultipartASR(t, wav, true, map[string]string{"model": "sensevoice"})
			t0 := time.Now()
			resp, err := client.Post(srv.URL+"/v1/audio/transcriptions", ct, bytes.NewReader(body))
			if err != nil {
				t.Fatalf("POST /v1/audio/transcriptions (long): %v", err)
			}
			respBody, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			dur := time.Since(t0)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("ASR long status=%d body=%s", resp.StatusCode, respBody)
			}
			var out struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(respBody, &out); err != nil {
				t.Fatalf("ASR long response JSON: %v; body=%s", err, respBody)
			}
			t.Logf("ASR long (model=%s audio=%s dur=%.2fs): %.3fs rtf=%.3f text_len=%d", cfg.ASRModel, longPath, durSec, dur.Seconds(), dur.Seconds()/durSec, len([]rune(out.Text)))
			base := filepath.Base(longPath)
			switch base {
			case "long_3x13s_42s.wav":
				if want := strings.Repeat(smokeLongPhrase, 3); out.Text != want {
					t.Errorf("ASR long text mismatch\n got: %q\nwant: %q", out.Text, want)
				}
			case "n150_sample_tts_fp32.wav", "n150_asr_in_fp32.wav":
				if out.Text != smokeLongPhrase {
					t.Errorf("ASR long text = %q, want %q", out.Text, smokeLongPhrase)
				}
			default:
				if out.Text == "" {
					t.Errorf("ASR long text is empty")
				}
			}
		})
	}

	// ---- TTS WAV：极短 "。" ----
	if doTTS {
		t.Run("tts-wav", func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"melotts","input":%q,"voice":"zh_CN","response_format":"wav","speed":1.0,"silence_scale":0.2}`, ttsText)
			t0 := time.Now()
			resp, err := client.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatalf("POST /v1/audio/speech: %v", err)
			}
			data, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			dur := time.Since(t0)
			if err != nil {
				t.Fatalf("read TTS WAV: %v", err)
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("TTS status=%d body=%s", resp.StatusCode, data)
			}
			if ct := resp.Header.Get("Content-Type"); ct != "audio/wav" {
				t.Errorf("Content-Type = %q, want audio/wav", ct)
			}
			rate, channels, bits, pcm := parseWAVAny(t, data)
			if rate != voicewav.SampleRateTTS || channels != 1 || bits != 16 {
				t.Errorf("WAV format = %d Hz %d ch %d-bit, want 44100/1/16", rate, channels, bits)
			}
			if len(pcm) == 0 || len(pcm)%2 != 0 {
				t.Errorf("WAV PCM len = %d, want positive even", len(pcm))
			}
			audioSec := float64(len(pcm)/2) / float64(rate)
			t.Logf("TTS WAV (input=%q): %.3fs audio=%.3fs rtf=%.3f bytes=%d text_len=%d", ttsText, dur.Seconds(), audioSec, dur.Seconds()/audioSec, len(data), len(pcm)/2)
		})
	}

	// ---- TTS 流式：极短 "。" -> s16le PCM + 头 ----
	if doStream {
		t.Run("tts-stream", func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"melotts","input":%q,"voice":"zh_CN","response_format":"pcm","speed":1.0,"silence_scale":0.2}`, ttsText)
			t0 := time.Now()
			resp, err := client.Post(srv.URL+"/v1/audio/speech/stream", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatalf("POST /v1/audio/speech/stream: %v", err)
			}
			data, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			dur := time.Since(t0)
			if err != nil {
				t.Fatalf("read TTS stream: %v; got %d bytes", err, len(data))
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("TTS stream status=%d body=%s", resp.StatusCode, data)
			}
			wantHeaders := map[string]string{
				"Content-Type":        "application/octet-stream",
				"X-Audio-Sample-Rate": "44100",
				"X-Audio-Width":       "2",
				"X-Audio-Channels":    "1",
				"X-Accel-Buffering":   "no",
			}
			for k, want := range wantHeaders {
				if got := resp.Header.Get(k); got != want {
					t.Errorf("header %s = %q, want %q", k, got, want)
				}
			}
			if len(data) == 0 || len(data)%2 != 0 {
				t.Errorf("stream PCM len = %d, want positive even", len(data))
			}
			if bytes.HasPrefix(data, []byte("RIFF")) {
				t.Errorf("stream body starts with RIFF; must be raw s16le PCM")
			}
			audioSec := float64(len(data)/2) / 44100.0
			t.Logf("TTS stream (input=%q): %.3fs audio=%.3fs rtf=%.3f pcm_bytes=%d samples=%d", ttsText, dur.Seconds(), audioSec, dur.Seconds()/audioSec, len(data), len(data)/2)
		})
	}
}

// smokeLongPhrase 是 13.6 s / 42 s（3×13.6 s）测试音频的标准文本。
const smokeLongPhrase = "人工智能语音合成技术近年来发展迅速已经广泛应用于智能客服车载导航和有声读物等场景本次测试用于评估在低功耗处理器上的实时合成与识别性能"

// parseWAVAny 解析任意采样率的 PCM16 WAV（仅用于烟测中校验 TTS 的 44.1 kHz WAV）。
func parseWAVAny(t *testing.T, data []byte) (rate, channels, bits int, pcm []byte) {
	t.Helper()
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		t.Fatalf("not RIFF/WAVE (len=%d)", len(data))
	}
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		bodyStart := pos + 8
		if size < 0 || bodyStart+size > len(data) {
			t.Fatalf("truncated WAV chunk %q", id)
		}
		body := data[bodyStart : bodyStart+size]
		switch id {
		case "fmt ":
			if size < 16 {
				t.Fatalf("short fmt chunk")
			}
			if tag := binary.LittleEndian.Uint16(body[0:2]); tag != 1 {
				t.Fatalf("format tag = %d, want 1", tag)
			}
			channels = int(binary.LittleEndian.Uint16(body[2:4]))
			rate = int(binary.LittleEndian.Uint32(body[4:8]))
			bits = int(binary.LittleEndian.Uint16(body[14:16]))
		case "data":
			pcm = append([]byte(nil), body...)
		}
		pos = bodyStart + size
		if size%2 == 1 && pos < len(data) {
			pos++
		}
	}
	if rate == 0 || pcm == nil {
		t.Fatalf("missing fmt/data (rate=%d pcm=%v)", rate, pcm != nil)
	}
	return rate, channels, bits, pcm
}

// procStatusKBForSmoke 读取 /proc/self/status 的字段（kB）；失败返回 -1。
func procStatusKBForSmoke(key string) int {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return -1
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, key+":") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				var v int
				if _, err := fmt.Sscanf(fields[1], "%d", &v); err == nil {
					return v
				}
			}
		}
	}
	return -1
}
