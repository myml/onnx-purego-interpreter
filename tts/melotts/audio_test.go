package melotts

import "testing"

// TestScaleSilenceFloat32Rounding 验证静音压缩使用 float32 乘法（与 sherpa 的
// ScaleSilence(float) 对齐）：49997 个静音样本、scale=0.667 时应得到 33348 个，
// 而不是 float64 计算再截断得到的 33347。
func TestScaleSilenceFloat32Rounding(t *testing.T) {
	const speech, silence = 100, 49997
	samples := make([]float32, speech+silence)
	for i := 0; i < speech; i++ {
		samples[i] = 1
	}
	out := scaleSilence(samples, 44100, 0.667)
	// 末尾静音区间 [100, 50097) 长度 49997 > 8883? 实际 threshold=8820；
	// 由于区间在末尾且 n-last > threshold，会被压缩为 float32(49997*0.667)=33348。
	if want := speech + 33348; len(out) != want {
		t.Fatalf("len(scaleSilence) = %d, want %d", len(out), want)
	}
	for i, v := range out[speech:] {
		if v != 0 {
			t.Fatalf("scaled silence[%d] = %v, want 0", i, v)
		}
	}
	// 无长静音、scale=1、非法 scale 都应原样返回。
	noSilence := []float32{1, 2, 3}
	if got := scaleSilence(noSilence, 44100, 0.5); len(got) != len(noSilence) {
		t.Fatalf("short signal len = %d, want %d", len(got), len(noSilence))
	}
	if got := scaleSilence(noSilence, 44100, 1); len(got) != len(noSilence) {
		t.Fatalf("scale=1 len = %d, want %d", len(got), len(noSilence))
	}
	if got := scaleSilence(noSilence, 44100, 0); len(got) != len(noSilence) {
		t.Fatalf("invalid scale len = %d, want %d", len(got), len(noSilence))
	}
}
