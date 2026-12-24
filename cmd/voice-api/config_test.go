package main

import (
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

// makeTTSDir 创建满足 validateMelottsDir 的临时目录（空文件即可，不加载模型）。
func makeTTSDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for _, name := range []string{"model.onnx", "tokens.txt", "lexicon.txt", "date.fst", "number.fst", "phone.fst", "new_heteronym.fst"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// makeASRDir 创建含指定模型文件与可选 tokens.txt 的临时目录。
func makeASRDir(t *testing.T, withFP32, withInt8, withTokens bool) string {
	t.Helper()
	dir := t.TempDir()
	if withFP32 {
		if err := os.WriteFile(filepath.Join(dir, "model.onnx"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if withInt8 {
		if err := os.WriteFile(filepath.Join(dir, "model.int8.onnx"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if withTokens {
		if err := os.WriteFile(filepath.Join(dir, "tokens.txt"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestParseFlagsDefaults(t *testing.T) {
	t.Setenv("MELOTTS_MODEL_DIR", "")
	t.Setenv("SENSEVOICE_MODEL_DIR", "")
	t.Setenv("SILERO_VAD_MODEL", "")
	cfg, err := parseFlags(nil, io.Discard)
	if err != nil {
		t.Fatalf("parseFlags(nil): %v", err)
	}
	if cfg.Listen != "127.0.0.1:7890" {
		t.Errorf("Listen = %q, want 127.0.0.1:7890", cfg.Listen)
	}
	if !cfg.EnableTTS || !cfg.EnableASR {
		t.Errorf("defaults: EnableTTS=%v EnableASR=%v, want both true", cfg.EnableTTS, cfg.EnableASR)
	}
	if cfg.Preload {
		t.Errorf("Preload = true, want false (lazy loading default)")
	}
	if cfg.ASRModel != "auto" || cfg.ASRLanguage != "auto" || cfg.ASRITN {
		t.Errorf("ASR defaults = model %q lang %q itn %v, want auto/auto/false", cfg.ASRModel, cfg.ASRLanguage, cfg.ASRITN)
	}
	if cfg.MelottsDir != "" || cfg.SenseVoiceDir != "" {
		t.Errorf("dirs = %q/%q, want empty without env", cfg.MelottsDir, cfg.SenseVoiceDir)
	}
	if !cfg.VADEnabled || cfg.VADMaxSeconds != 10.0 || cfg.VADModelPath != "" {
		t.Errorf("VAD defaults = enabled:%v max:%v model:%q, want true/10/empty", cfg.VADEnabled, cfg.VADMaxSeconds, cfg.VADModelPath)
	}

	// 环境变量作为默认值。
	t.Setenv("MELOTTS_MODEL_DIR", "/models/melo")
	t.Setenv("SENSEVOICE_MODEL_DIR", "/models/sv")
	t.Setenv("SILERO_VAD_MODEL", "/models/vad/silero_vad.onnx")
	cfg, err = parseFlags(nil, io.Discard)
	if err != nil {
		t.Fatalf("parseFlags(env): %v", err)
	}
	if cfg.MelottsDir != "/models/melo" || cfg.SenseVoiceDir != "/models/sv" || cfg.VADModelPath != "/models/vad/silero_vad.onnx" {
		t.Errorf("env defaults = %q/%q/%q", cfg.MelottsDir, cfg.SenseVoiceDir, cfg.VADModelPath)
	}
}

func TestParseFlagsValues(t *testing.T) {
	t.Setenv("MELOTTS_MODEL_DIR", "")
	t.Setenv("SENSEVOICE_MODEL_DIR", "")
	t.Setenv("SILERO_VAD_MODEL", "")
	args := []string{
		"-listen", "127.0.0.1:9999",
		"-melotts-dir", "/m",
		"-melotts-model-file", "custom.onnx",
		"-sensevoice-dir", "/s",
		"-asr-model", "int8",
		"-asr-itn",
		"-asr-language", "zh",
		"-enable-tts=false",
		"-enable-asr=true",
		"-preload",
		"-vad=false",
		"-vad-model", "/vad/silero_vad.onnx",
		"-vad-max-seconds", "8",
	}
	cfg, err := parseFlags(args, io.Discard)
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	if cfg.Listen != "127.0.0.1:9999" || cfg.MelottsDir != "/m" || cfg.MelottsModelFile != "custom.onnx" ||
		cfg.SenseVoiceDir != "/s" || cfg.ASRModel != "int8" || !cfg.ASRITN || cfg.ASRLanguage != "zh" ||
		cfg.EnableTTS || !cfg.EnableASR || !cfg.Preload ||
		cfg.VADEnabled || cfg.VADModelPath != "/vad/silero_vad.onnx" || cfg.VADMaxSeconds != 8 {
		t.Errorf("parsed config = %+v", cfg)
	}

	if _, err := parseFlags([]string{"positional"}, io.Discard); err == nil {
		t.Errorf("positional arg: expected error")
	}
	if _, err := parseFlags([]string{"-unknown-flag"}, io.Discard); err == nil {
		t.Errorf("unknown flag: expected error")
	}
	if _, err := parseFlags([]string{"-h"}, io.Discard); !errors.Is(err, flag.ErrHelp) {
		t.Errorf("-h: err = %v, want flag.ErrHelp", err)
	}
}

func TestValidateConfig(t *testing.T) {
	validTTS := makeTTSDir(t)
	validASR := makeASRDir(t, false, true, true) // 仅 int8
	invalidTTS := makeTTSDir(t)
	if err := os.Remove(filepath.Join(invalidTTS, "new_heteronym.fst")); err != nil {
		t.Fatal(err)
	}

	base := func() config {
		return config{Listen: "127.0.0.1:7890", EnableTTS: true, EnableASR: true, ASRModel: "auto", ASRLanguage: "auto"}
	}

	t.Run("both disabled", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS, cfg.EnableASR = false, false
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "both TTS and ASR are disabled") {
			t.Errorf("err = %v, want both-disabled error", err)
		}
	})
	t.Run("empty listen", func(t *testing.T) {
		cfg := base()
		cfg.Listen = "  "
		cfg.EnableASR = false
		cfg.MelottsDir = validTTS
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "-listen") {
			t.Errorf("err = %v, want -listen error", err)
		}
	})
	t.Run("tts dir empty", func(t *testing.T) {
		cfg := base()
		cfg.EnableASR = false
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "-melotts-dir is empty") || !strings.Contains(err.Error(), "-enable-tts=false") {
			t.Errorf("err = %v, want clear -melotts-dir hint", err)
		}
	})
	t.Run("tts dir missing", func(t *testing.T) {
		cfg := base()
		cfg.EnableASR = false
		cfg.MelottsDir = filepath.Join(t.TempDir(), "nope")
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "TTS enabled but") || !strings.Contains(err.Error(), "nope") {
			t.Errorf("err = %v", err)
		}
	})
	t.Run("tts required file missing", func(t *testing.T) {
		cfg := base()
		cfg.EnableASR = false
		cfg.MelottsDir = invalidTTS
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "new_heteronym.fst") {
			t.Errorf("err = %v, want missing FST", err)
		}
	})
	t.Run("asr dir empty", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "-sensevoice-dir is empty") || !strings.Contains(err.Error(), "-enable-asr=false") {
			t.Errorf("err = %v, want clear -sensevoice-dir hint", err)
		}
	})
	t.Run("asr model auto with only int8", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		if err := validateConfig(&cfg); err != nil {
			t.Errorf("err = %v, want nil (auto should fall back to int8)", err)
		}
	})
	t.Run("asr explicit fp32 missing", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.ASRModel = "fp32"
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "model.onnx") {
			t.Errorf("err = %v, want missing model.onnx", err)
		}
	})
	t.Run("asr invalid model selector", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.ASRModel = "nonsense"
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "invalid -asr-model") {
			t.Errorf("err = %v, want invalid -asr-model", err)
		}
	})
	t.Run("asr tokens missing", func(t *testing.T) {
		dir := makeASRDir(t, true, false, false)
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = dir
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "tokens.txt") {
			t.Errorf("err = %v, want tokens.txt error", err)
		}
	})
	t.Run("asr invalid language", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.ASRLanguage = "fr"
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "invalid -asr-language") {
			t.Errorf("err = %v, want invalid language", err)
		}
	})
	t.Run("asr language case normalized", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.ASRLanguage = "ZH"
		cfg.ASRModel = "INT8"
		if err := validateConfig(&cfg); err != nil {
			t.Fatalf("err = %v", err)
		}
		if cfg.ASRLanguage != "zh" || cfg.ASRModel != "int8" {
			t.Errorf("normalized = %q/%q, want zh/int8", cfg.ASRLanguage, cfg.ASRModel)
		}
	})
	t.Run("tts only ok (asr disabled ignores empty dir)", func(t *testing.T) {
		cfg := base()
		cfg.EnableASR = false
		cfg.MelottsDir = validTTS
		cfg.ASRLanguage = "fr" // ASR 关闭时不校验
		if err := validateConfig(&cfg); err != nil {
			t.Errorf("err = %v, want nil", err)
		}
	})
	t.Run("asr only ok (tts disabled ignores empty dir)", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		if err := validateConfig(&cfg); err != nil {
			t.Errorf("err = %v, want nil", err)
		}
	})
	t.Run("vad max seconds out of range", func(t *testing.T) {
		for _, bad := range []float64{1, 16, -3} {
			cfg := base()
			cfg.EnableTTS = false
			cfg.SenseVoiceDir = validASR
			cfg.VADEnabled = true
			cfg.VADMaxSeconds = bad
			if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "-vad-max-seconds") {
				t.Errorf("vad-max-seconds=%v: err=%v, want range error", bad, err)
			}
		}
	})
	t.Run("explicit missing vad model", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.VADEnabled = true
		cfg.VADMaxSeconds = 10
		cfg.VADModelPath = filepath.Join(t.TempDir(), "missing.onnx")
		if err := validateConfig(&cfg); err == nil || !strings.Contains(err.Error(), "VAD model file") {
			t.Errorf("err = %v, want missing VAD model error", err)
		}
	})
	t.Run("explicit vad model ok", func(t *testing.T) {
		vadFile := filepath.Join(t.TempDir(), "silero_vad.onnx")
		if err := os.WriteFile(vadFile, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.VADEnabled = true
		cfg.VADMaxSeconds = 10
		cfg.VADModelPath = vadFile
		if err := validateConfig(&cfg); err != nil {
			t.Errorf("err = %v, want nil", err)
		}
	})
	t.Run("vad disabled ignores bad max/model", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.VADEnabled = false
		cfg.VADMaxSeconds = 99
		cfg.VADModelPath = "/no/such.onnx"
		if err := validateConfig(&cfg); err != nil {
			t.Errorf("err = %v, want nil when -vad=false", err)
		}
	})
	t.Run("vad zero max normalized to 10", func(t *testing.T) {
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = validASR
		cfg.VADEnabled = true
		cfg.VADMaxSeconds = 0
		if err := validateConfig(&cfg); err != nil {
			t.Fatalf("err = %v", err)
		}
		if cfg.VADMaxSeconds != 10 {
			t.Errorf("VADMaxSeconds = %v, want 10", cfg.VADMaxSeconds)
		}
	})
	t.Run("custom relative and absolute onnx paths", func(t *testing.T) {
		dir := makeASRDir(t, false, false, true)
		sub := filepath.Join(dir, "sub")
		if err := os.MkdirAll(sub, 0o755); err != nil {
			t.Fatal(err)
		}
		custom := filepath.Join(sub, "CustomInt8.onnx")
		if err := os.WriteFile(custom, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		for _, sel := range []string{"sub/CustomInt8.onnx", custom} {
			cfg := base()
			cfg.EnableTTS = false
			cfg.SenseVoiceDir = dir
			cfg.ASRModel = sel
			if err := validateConfig(&cfg); err != nil {
				t.Errorf("selector %q: err = %v, want nil", sel, err)
			}
		}
		// 大小写敏感路径不应被强制转小写。
		cfg := base()
		cfg.EnableTTS = false
		cfg.SenseVoiceDir = dir
		cfg.ASRModel = "sub/CustomInt8.onnx"
		if err := validateConfig(&cfg); err != nil {
			t.Fatalf("validate custom path: %v", err)
		}
		if cfg.ASRModel != "sub/CustomInt8.onnx" {
			t.Errorf("ASRModel = %q, want original case preserved", cfg.ASRModel)
		}
	})
}

func TestLazyBackends(t *testing.T) {
	t.Run("disabled tts", func(t *testing.T) {
		svc := newMelottsService(false, "", "")
		if _, _, err := svc.Synthesize("x", 1, 0.2); !errors.Is(err, errBackendDisabled) {
			t.Errorf("Synthesize err = %v, want errBackendDisabled", err)
		}
		if err := svc.SynthesizeStream("x", 1, 0.2, func([]float32, int, bool) error { return nil }); !errors.Is(err, errBackendDisabled) {
			t.Errorf("SynthesizeStream err = %v, want errBackendDisabled", err)
		}
		if st := svc.Status(); st.Enabled || st.Loaded || st.Error != "" {
			t.Errorf("status = %+v, want zero-ish disabled status", st)
		}
		if err := svc.Warm(); err != nil {
			t.Errorf("Warm = %v, want nil for disabled", err)
		}
	})
	t.Run("tts load failure is cached", func(t *testing.T) {
		svc := newMelottsService(true, t.TempDir(), "")
		_, _, err := svc.Synthesize("x", 1, 0.2)
		if !errors.Is(err, errBackendUnavailable) {
			t.Fatalf("Synthesize err = %v, want errBackendUnavailable", err)
		}
		st := svc.Status()
		if !st.Enabled || st.Loaded || st.Error == "" {
			t.Errorf("status = %+v, want enabled, not loaded, error set", st)
		}
		firstErr := st.Error
		_, _, err2 := svc.Synthesize("x", 1, 0.2)
		if !errors.Is(err2, errBackendUnavailable) {
			t.Errorf("second Synthesize err = %v, want errBackendUnavailable", err2)
		}
		if svc.Status().Error != firstErr {
			t.Errorf("load error not cached: %q -> %q", firstErr, svc.Status().Error)
		}
		if err := svc.Warm(); !errors.Is(err, errBackendUnavailable) {
			t.Errorf("Warm err = %v, want errBackendUnavailable", err)
		}
		if err := svc.SynthesizeStream("x", 1, 0.2, func([]float32, int, bool) error { return nil }); !errors.Is(err, errBackendUnavailable) {
			t.Errorf("SynthesizeStream err = %v, want errBackendUnavailable", err)
		}
	})
	t.Run("disabled asr", func(t *testing.T) {
		svc := newSenseVoiceService(false, "", "auto", "auto", false, vad.DefaultConfig())
		if _, err := svc.Transcribe(make([]float32, 800)); !errors.Is(err, errBackendDisabled) {
			t.Errorf("Transcribe err = %v, want errBackendDisabled", err)
		}
		if st := svc.Status(); st.Enabled || st.Loaded || st.Error != "" {
			t.Errorf("status = %+v", st)
		}
		if err := svc.Warm(); err != nil {
			t.Errorf("Warm = %v, want nil", err)
		}
	})
	t.Run("asr load failure is cached", func(t *testing.T) {
		svc := newSenseVoiceService(true, t.TempDir(), "auto", "auto", false, vad.DefaultConfig())
		_, err := svc.Transcribe(make([]float32, 800))
		if !errors.Is(err, errBackendUnavailable) {
			t.Fatalf("Transcribe err = %v, want errBackendUnavailable", err)
		}
		st := svc.Status()
		if !st.Enabled || st.Loaded || st.Error == "" {
			t.Errorf("status = %+v, want enabled/not-loaded/error", st)
		}
		if err := svc.Warm(); !errors.Is(err, errBackendUnavailable) {
			t.Errorf("Warm err = %v, want errBackendUnavailable", err)
		}
	})
	t.Run("newApp disabled backends warm nil", func(t *testing.T) {
		a := newApp(config{})
		if err := a.Warm(); err != nil {
			t.Errorf("Warm = %v, want nil when both backends disabled", err)
		}
		if st := a.ttsStatus(); st.Enabled {
			t.Errorf("tts enabled = true, want false")
		}
		if st := a.asrStatus(); st.Enabled {
			t.Errorf("asr enabled = true, want false")
		}
	})
}
