// 本文件定义 voice-api 的命令行参数与启动前校验（模型目录/文件、开关等）。
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// config 是 voice-api 的运行配置（全部来自命令行 flags 与两个环境变量默认值）。
type config struct {
	Listen           string
	MelottsDir       string
	MelottsModelFile string
	SenseVoiceDir    string
	ASRModel         string
	ASRITN           bool
	ASRLanguage      string
	EnableTTS        bool
	EnableASR        bool
	Preload          bool

	// 长音频分段（ASR）：默认启用；短音频（≤ VADMaxSeconds）原样单段；见 stt/vad、stt/sensevoice。
	VADEnabled    bool
	VADModelPath  string
	VADMaxSeconds float64
}

// defaultConfig 返回默认配置：两个后端都启用但默认**懒加载**（首次请求才加载模型），
// 默认监听 127.0.0.1:7890；模型目录默认读 MELOTTS_MODEL_DIR / SENSEVOICE_MODEL_DIR。
func defaultConfig() config {
	return config{
		Listen:        "127.0.0.1:7890",
		MelottsDir:    os.Getenv("MELOTTS_MODEL_DIR"),
		SenseVoiceDir: os.Getenv("SENSEVOICE_MODEL_DIR"),
		ASRModel:      "auto",
		ASRLanguage:   "auto",
		EnableTTS:     true,
		EnableASR:     true,
		// Silero VAD 路径默认读 SILERO_VAD_MODEL；为空时启动后按 -sensevoice-dir 自动查找，
		// 找不到则用能量分段（不阻止启动）。
		VADEnabled:    true,
		VADModelPath:  os.Getenv("SILERO_VAD_MODEL"),
		VADMaxSeconds: 10.0,
	}
}

// parseFlags 解析命令行参数。使用独立 FlagSet 便于测试；-h/--help 返回 flag.ErrHelp。
func parseFlags(args []string, stderr io.Writer) (config, error) {
	cfg := defaultConfig()
	if stderr == nil {
		stderr = io.Discard
	}
	fs := flag.NewFlagSet("voice-api", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&cfg.Listen, "listen", cfg.Listen, "HTTP 监听地址（默认 127.0.0.1:7890；bridge 可指向同一端口）")
	fs.StringVar(&cfg.MelottsDir, "melotts-dir", cfg.MelottsDir, "MeloTTS 模型目录（需含 model.onnx、lexicon.txt、tokens.txt 与 4 个规则 FST；默认 $MELOTTS_MODEL_DIR）")
	fs.StringVar(&cfg.MelottsModelFile, "melotts-model-file", cfg.MelottsModelFile, "覆盖 MeloTTS 模型文件（相对 -melotts-dir 或绝对路径；空=model.onnx）")
	fs.StringVar(&cfg.SenseVoiceDir, "sensevoice-dir", cfg.SenseVoiceDir, "SenseVoice 模型目录（需含 model.onnx 或 model.int8.onnx 与 tokens.txt；默认 $SENSEVOICE_MODEL_DIR）")
	fs.StringVar(&cfg.ASRModel, "asr-model", cfg.ASRModel, "ASR 模型：auto|fp32|int8|.onnx 路径（默认 auto：优先 fp32，其次 int8）")
	fs.BoolVar(&cfg.ASRITN, "asr-itn", cfg.ASRITN, "ASR 是否启用 ITN（标点/数字；默认 false，与 N150 现网一致）")
	fs.StringVar(&cfg.ASRLanguage, "asr-language", cfg.ASRLanguage, "ASR 语种提示：auto|zh|en|yue|ja|ko（默认 auto；不建议强指向）")
	fs.BoolVar(&cfg.EnableTTS, "enable-tts", cfg.EnableTTS, "启用 TTS 后端（/v1/audio/speech 与 /stream）；false 时这些端点返回 503 JSON")
	fs.BoolVar(&cfg.EnableASR, "enable-asr", cfg.EnableASR, "启用 ASR 后端（/v1/audio/transcriptions）；false 时返回 503 JSON")
	fs.BoolVar(&cfg.Preload, "preload", cfg.Preload, "启动时立即加载已启用后端（默认懒加载：首次请求才加载模型）；preload 便于启动即暴露模型错误")
	fs.BoolVar(&cfg.VADEnabled, "vad", cfg.VADEnabled, "ASR 长音频自动分段（Silero VAD + 能量回退）；默认 true；false=整段识别（N150 长音频可能 OOM）")
	fs.StringVar(&cfg.VADModelPath, "vad-model", cfg.VADModelPath, "Silero VAD v5 ONNX 路径；空=自动查找（<sensevoice-dir>/vad 或父目录/vad），找不到则能量分段；默认 $SILERO_VAD_MODEL")
	fs.Float64Var(&cfg.VADMaxSeconds, "vad-max-seconds", cfg.VADMaxSeconds, "长音频分段单段上限秒数（默认 10；允许 2–15；N150 建议 <=10）")
	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	if fs.NArg() > 0 {
		return cfg, fmt.Errorf("unexpected positional argument(s): %q", fs.Args())
	}
	return cfg, nil
}

// validateConfig 在启动时校验开关、模型目录/文件与语种参数；对缺失/错误给出可操作的提示。
// 已禁用的后端不做任何校验（因此只跑 ASR 时无需 -melotts-dir，反之亦然）。
func validateConfig(cfg *config) error {
	cfg.Listen = strings.TrimSpace(cfg.Listen)
	if cfg.Listen == "" {
		return errors.New("-listen must not be empty")
	}
	if !cfg.EnableTTS && !cfg.EnableASR {
		return errors.New("both TTS and ASR are disabled; enable at least one (-enable-tts / -enable-asr)")
	}
	if cfg.EnableTTS {
		cfg.MelottsDir = strings.TrimSpace(cfg.MelottsDir)
		cfg.MelottsModelFile = strings.TrimSpace(cfg.MelottsModelFile)
		if err := validateMelottsDir(cfg.MelottsDir, cfg.MelottsModelFile); err != nil {
			return fmt.Errorf("TTS enabled but %w\n  hint: pass -melotts-dir <dir> (or set MELOTTS_MODEL_DIR), or pass -enable-tts=false to disable TTS", err)
		}
	}
	if cfg.EnableASR {
		cfg.SenseVoiceDir = strings.TrimSpace(cfg.SenseVoiceDir)
		// 注意：关键字统一为小写；自定义 .onnx 路径保留原始大小写（文件系统可能区分大小写）。
		cfg.ASRModel = strings.TrimSpace(cfg.ASRModel)
		switch strings.ToLower(cfg.ASRModel) {
		case "":
			cfg.ASRModel = "auto"
		case "auto", "fp32", "f32", "float32", "model.onnx", "int8", "i8", "quantized", "model.int8.onnx":
			cfg.ASRModel = strings.ToLower(cfg.ASRModel)
		}
		cfg.ASRLanguage = strings.ToLower(strings.TrimSpace(cfg.ASRLanguage))
		if cfg.ASRLanguage == "" {
			cfg.ASRLanguage = "auto"
		}
		if err := validateSenseVoiceDir(cfg.SenseVoiceDir, cfg.ASRModel); err != nil {
			return fmt.Errorf("ASR enabled but %w\n  hint: pass -sensevoice-dir <dir> (or set SENSEVOICE_MODEL_DIR), check -asr-model, or pass -enable-asr=false to disable ASR", err)
		}
		if !allowedASRLanguage(cfg.ASRLanguage) {
			return fmt.Errorf("invalid -asr-language %q (valid: auto, zh, en, yue, ja, ko); pass -enable-asr=false to disable ASR", cfg.ASRLanguage)
		}
		if cfg.VADEnabled {
			if cfg.VADMaxSeconds == 0 {
				cfg.VADMaxSeconds = 10.0
			}
			if cfg.VADMaxSeconds < 2 || cfg.VADMaxSeconds > 15 {
				return fmt.Errorf("invalid -vad-max-seconds %v (allowed 2–15; N150 建议 <=10)", cfg.VADMaxSeconds)
			}
			cfg.VADModelPath = strings.TrimSpace(cfg.VADModelPath)
			if cfg.VADModelPath != "" && !regularFile(cfg.VADModelPath) {
				return fmt.Errorf("VAD model file %q not found (pass an existing -vad-model, or leave it empty for auto-discovery/energy fallback)", cfg.VADModelPath)
			}
		}
	}
	return nil
}

// allowedASRLanguage 判断语种名是否为 sensevoice 支持的值。
func allowedASRLanguage(lang string) bool {
	switch lang {
	case "auto", "zh", "en", "yue", "ja", "ko":
		return true
	default:
		return false
	}
}

// regularFile 判断路径存在且是普通文件。
func regularFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

// validateMelottsDir 校验 MeloTTS 目录与默认所需文件（纯 Go 路径：model.onnx、lexicon.txt、
// tokens.txt 与 4 个规则 FST）。仅做存在性检查，不加载模型（避免启动即占内存）。
func validateMelottsDir(dir, modelFile string) error {
	if dir == "" {
		return errors.New("-melotts-dir is empty")
	}
	st, err := os.Stat(dir)
	if err != nil {
		return fmt.Errorf("MeloTTS model directory %q: %w", dir, err)
	}
	if !st.IsDir() {
		return fmt.Errorf("MeloTTS model directory %q is not a directory", dir)
	}
	mf := modelFile
	if mf == "" {
		mf = "model.onnx"
	}
	if !filepath.IsAbs(mf) {
		mf = filepath.Join(dir, mf)
	}
	required := []string{mf, filepath.Join(dir, "tokens.txt"), filepath.Join(dir, "lexicon.txt"),
		filepath.Join(dir, "date.fst"), filepath.Join(dir, "number.fst"), filepath.Join(dir, "phone.fst"),
		filepath.Join(dir, "new_heteronym.fst")}
	var missing []string
	for _, p := range required {
		if !regularFile(p) {
			missing = append(missing, p)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("MeloTTS required file(s) missing: %s", strings.Join(missing, ", "))
	}
	return nil
}

// validateSenseVoiceDir 校验 SenseVoice 目录、所选模型文件与 tokens.txt 是否存在。
// 选择语义与 stt/sensevoice 保持一致：auto 优先 model.onnx 再 model.int8.onnx；
// fp32/int8 显式；其它值需为 .onnx 路径（相对目录或绝对）。
func validateSenseVoiceDir(dir, model string) error {
	if dir == "" {
		return errors.New("-sensevoice-dir is empty")
	}
	st, err := os.Stat(dir)
	if err != nil {
		return fmt.Errorf("SenseVoice model directory %q: %w", dir, err)
	}
	if !st.IsDir() {
		return fmt.Errorf("SenseVoice model directory %q is not a directory", dir)
	}
	fp32 := filepath.Join(dir, "model.onnx")
	int8 := filepath.Join(dir, "model.int8.onnx")
	var candidates []string
	switch strings.ToLower(strings.TrimSpace(model)) {
	case "", "auto":
		candidates = []string{fp32, int8}
	case "fp32", "f32", "float32", "model.onnx":
		candidates = []string{fp32}
	case "int8", "i8", "quantized", "model.int8.onnx":
		candidates = []string{int8}
	default:
		p := model
		if !filepath.IsAbs(p) {
			p = filepath.Join(dir, p)
		}
		if !strings.HasSuffix(strings.ToLower(p), ".onnx") {
			return fmt.Errorf("invalid -asr-model %q (use auto, fp32, int8, or a .onnx path)", model)
		}
		candidates = []string{p}
	}
	found := false
	for _, p := range candidates {
		if regularFile(p) {
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("ASR model not found for -asr-model %q under %q (expected one of: %s)", model, dir, strings.Join(candidates, ", "))
	}
	if !regularFile(filepath.Join(dir, "tokens.txt")) {
		return fmt.Errorf("ASR tokens file missing: %s", filepath.Join(dir, "tokens.txt"))
	}
	return nil
}
