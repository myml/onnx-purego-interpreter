package melotts

import (
	"os"
	"path/filepath"
	"testing"
)

// TestSynthesizeShortTextSmoke 是门控的模型 smoke test：默认跳过，设置
// MELOTTS_E2E=1 且 MELOTTS_MODEL_DIR 指向含 model.onnx 的目录时运行。
//
// 选择 "。" 是因为它只产生 L=3 的输入，能覆盖 MeloTTS 图中的负 padding 裁剪路径
// （opset Pad 负 pads）；普通长句不会走到该路径。期望样本数来自目标模型在
// noise_scale=0、length_scale=1、silence_scale=1 下的确定性输出（与 ORT 11264 一致）。
func TestSynthesizeShortTextSmoke(t *testing.T) {
	if os.Getenv("MELOTTS_E2E") != "1" {
		t.Skip("设置 MELOTTS_E2E=1 后运行模型 smoke test（约 12s/次）")
	}
	dir := testModelDir(t)
	if _, err := os.Stat(filepath.Join(dir, "model.onnx")); err != nil {
		t.Skipf("缺少 model.onnx: %v", err)
	}
	synth, err := New(dir)
	if err != nil {
		t.Fatal(err)
	}
	res, err := synth.Synthesize("。", WithSynthNoise(0, 0), WithSynthSilenceScale(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Sentences) != 1 {
		t.Fatalf("sentences = %d, want 1", len(res.Sentences))
	}
	if len(res.Samples) != 11264 {
		t.Fatalf("samples = %d, want 11264", len(res.Samples))
	}
	if res.SampleRate != 44100 {
		t.Fatalf("sample rate = %d, want 44100", res.SampleRate)
	}
	for i, v := range res.Samples {
		if v != v {
			t.Fatalf("NaN sample at %d", i)
		}
	}
}
