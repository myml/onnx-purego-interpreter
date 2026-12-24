package sensevoice

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice/internal/wav"
)

const (
	// 默认模型目录来自本次调研的本机产物；可用 SENSEVOICE_MODEL_DIR 覆盖。
	defaultModelDir = "/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
	// 默认音频目录（13.6 s 长音频等）；可用 SENSEVOICE_AUDIO_DIR 覆盖。
	defaultAudioDir = "/root/n150/work/models/sensevoice/audios"
	testdataDir     = "testdata"
)

// expectedFile 对应 testdata/expected.json 中的期望文本与元数据。
type expectedFile struct {
	Zh struct {
		Wav         string `json:"wav"`
		Noitn       string `json:"noitn"`
		NoitnLangZh string `json:"noitn_lang_zh"`
		ITN         string `json:"itn"`
		Language    string `json:"language"`
		Emotion     string `json:"emotion"`
		Event       string `json:"event"`
	} `json:"zh"`
	En struct {
		Wav       string `json:"wav"`
		FP32Noitn string `json:"fp32_noitn"`
		Int8Noitn string `json:"int8_noitn"`
		Language  string `json:"language"`
		Emotion   string `json:"emotion"`
		Event     string `json:"event"`
	} `json:"en"`
	Zh2s struct {
		Samples     int    `json:"samples"`
		Noitn       string `json:"noitn"`
		NoitnLangZh string `json:"noitn_lang_zh"`
		ITN         string `json:"itn"`
		Language    string `json:"language"`
		Emotion     string `json:"emotion"`
		Event       string `json:"event"`
	} `json:"zh_2s"`
}

// loadExpected 读取 testdata/expected.json。
func loadExpected(t *testing.T) expectedFile {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(testdataDir, "expected.json"))
	if err != nil {
		t.Fatalf("read expected.json: %v", err)
	}
	var e expectedFile
	if err := json.Unmarshal(b, &e); err != nil {
		t.Fatalf("parse expected.json: %v", err)
	}
	return e
}

// modelFileDir 返回包含指定模型文件的模型目录；找不到时跳过测试。
func modelFileDir(t testing.TB, modelFile string) string {
	t.Helper()
	dir := os.Getenv("SENSEVOICE_MODEL_DIR")
	if dir == "" {
		dir = defaultModelDir
	}
	if _, err := os.Stat(filepath.Join(dir, modelFile)); err != nil {
		t.Skipf("skip: %s not available under %s (set SENSEVOICE_MODEL_DIR to override): %v", modelFile, dir, err)
	}
	return dir
}

// audioFile 返回 13.6 s 测试音频路径；缺失时跳过。
func audioFile(t testing.TB, name string) string {
	t.Helper()
	dir := os.Getenv("SENSEVOICE_AUDIO_DIR")
	if dir == "" {
		dir = defaultAudioDir
	}
	p := filepath.Join(dir, name)
	if _, err := os.Stat(p); err != nil {
		t.Skipf("skip: audio %s not available (set SENSEVOICE_AUDIO_DIR to override): %v", p, err)
	}
	return p
}

// readRawF32 读取原始 little-endian float32 数组（测试参考数据）。
func readRawF32(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(b)%4 != 0 {
		t.Fatalf("%s: size %d not a multiple of 4", path, len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
	}
	return out
}

// readRawS16 读取原始 little-endian int16 数组。
func readRawS16(t *testing.T, path string) []int16 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(b)%2 != 0 {
		t.Fatalf("%s: size %d not a multiple of 2", path, len(b))
	}
	out := make([]int16, len(b)/2)
	for i := range out {
		out[i] = int16(binary.LittleEndian.Uint16(b[i*2 : i*2+2]))
	}
	return out
}

// featureBin 是测试用特征文件格式：int32 T、D、language、text_norm 后跟 T*D 个 float32。
type featureBin struct {
	Frames   int
	Dim      int
	Language int32
	TextNorm int32
	Features []float32
}

// readFeatureBin 读取 experiments/make_features.py 生成的特征二进制（已拷入 testdata）。
func readFeatureBin(t *testing.T, path string) featureBin {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(b) < 16 {
		t.Fatalf("%s: too small (%d bytes)", path, len(b))
	}
	fb := featureBin{
		Frames:   int(int32(binary.LittleEndian.Uint32(b[0:4]))),
		Dim:      int(int32(binary.LittleEndian.Uint32(b[4:8]))),
		Language: int32(binary.LittleEndian.Uint32(b[8:12])),
		TextNorm: int32(binary.LittleEndian.Uint32(b[12:16])),
	}
	n := fb.Frames * fb.Dim
	if len(b) != 16+4*n {
		t.Fatalf("%s: size %d != 16 + 4*%d*%d", path, len(b), fb.Frames, fb.Dim)
	}
	fb.Features = make([]float32, n)
	for i := range fb.Features {
		fb.Features[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[16+i*4 : 20+i*4]))
	}
	return fb
}

// readWAV 读取 16 kHz 单声道 WAV，返回归一化 float32 与原始 int16。
func readWAV(t testing.TB, path string) (pcmF []float32, pcm16 []int16) {
	t.Helper()
	s16, err := wav.ReadInt16(path)
	if err != nil {
		t.Fatalf("read wav %s: %v", path, err)
	}
	f := make([]float32, len(s16))
	for i, v := range s16 {
		f[i] = float32(v) / 32768.0
	}
	return f, s16
}

// floatDiff 返回两个等长 float32 切片的最大绝对差与平均绝对差。
func floatDiff(a, b []float32) (maxDiff, meanDiff float64) {
	if len(a) != len(b) {
		return math.Inf(1), math.Inf(1)
	}
	var sum float64
	for i := range a {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > maxDiff {
			maxDiff = d
		}
		sum += d
	}
	if len(a) > 0 {
		meanDiff = sum / float64(len(a))
	}
	return maxDiff, meanDiff
}

// recognizerCache 让多个测试复用同一个已加载的 Recognizer，避免重复加载 fp32 模型。
var (
	recognizerCacheMu sync.Mutex
	recognizerCache   = map[string]*Recognizer{}
)

// sharedRecognizer 按模型格式加载并缓存测试用 Recognizer（Language=auto，默认 ITN=false）。
// 模型文件缺失时跳过当前测试。
func sharedRecognizer(t *testing.T, model string) *Recognizer {
	t.Helper()
	modelFile := "model.onnx"
	if model == "int8" {
		modelFile = "model.int8.onnx"
	}
	dir := modelFileDir(t, modelFile)

	recognizerCacheMu.Lock()
	defer recognizerCacheMu.Unlock()
	key := dir + "|" + model
	if r, ok := recognizerCache[key]; ok {
		return r
	}
	r, err := New(dir, Options{Model: model, Language: "auto"})
	if err != nil {
		t.Fatalf("New(%q, Model=%q): %v", dir, model, err)
	}
	recognizerCache[key] = r
	return r
}
