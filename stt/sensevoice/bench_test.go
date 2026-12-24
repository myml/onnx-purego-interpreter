package sensevoice

import (
	"path/filepath"
	"testing"
	"time"
)

// modelFileFor 返回模型格式对应的文件名。
func modelFileFor(model string) string {
	if model == "int8" {
		return "model.int8.onnx"
	}
	return "model.onnx"
}

// benchTranscribe 是一个公共基准：从 WAV 读取 PCM -> 加载模型（不计时）-> 循环 Transcribe。
// samples>0 时截取前 samples 个样本；wavRel 非空时从模型目录读取该 wav，否则从
// SENSEVOICE_AUDIO_DIR（默认本机实验音频目录）读取 audioName。
func benchTranscribe(b *testing.B, model string, samples int, wavRel, audioName string) {
	b.Helper()
	var pcm []float32
	if wavRel != "" {
		dir := modelFileDir(b, wavRel)
		pcm, _ = readWAV(b, filepath.Join(dir, wavRel))
	} else {
		pcm, _ = readWAV(b, audioFile(b, audioName))
	}
	if samples > 0 && len(pcm) > samples {
		pcm = pcm[:samples]
	}
	if len(pcm) == 0 {
		b.Fatalf("empty audio")
	}
	dir := modelFileDir(b, modelFileFor(model))
	r, err := New(dir, Options{Model: model, Language: "auto"})
	if err != nil {
		b.Fatalf("New: %v", err)
	}

	durSec := float64(len(pcm)) / SampleRate
	b.ReportAllocs()
	b.ResetTimer()
	var last time.Duration
	for i := 0; i < b.N; i++ {
		start := time.Now()
		if _, err := r.Transcribe(pcm); err != nil {
			b.Fatalf("Transcribe: %v", err)
		}
		last = time.Since(start)
	}
	b.StopTimer()
	if b.N > 0 {
		b.ReportMetric(last.Seconds()/durSec, "rtf")
	}
}

// BenchmarkTranscribe2s 测 2 s 音频（zh.wav 前 2 s）的纯 Go 端到端耗时。
// 模型缺失时自动 Skip。建议：go test ./stt/sensevoice -run '^$' -bench BenchmarkTranscribe2s -benchtime 3x
func BenchmarkTranscribe2s(b *testing.B) {
	for _, model := range []string{"fp32", "int8"} {
		b.Run(model, func(b *testing.B) {
			benchTranscribe(b, model, 32000, "test_wavs/zh.wav", "")
		})
	}
}

// BenchmarkTranscribe13s 测 13.6 s 音频（N150 TTS 样本）的纯 Go 端到端耗时与 RTF。
// 纯 Go 每次 13.6 s 音频在 4 vCPU 上约需 14–16 s（fp32）/13 s（int8），故用 -benchtime 1x。
func BenchmarkTranscribe13s(b *testing.B) {
	for _, model := range []string{"fp32", "int8"} {
		b.Run(model, func(b *testing.B) {
			benchTranscribe(b, model, 0, "", "n150_sample_tts_fp32.wav")
		})
	}
}
