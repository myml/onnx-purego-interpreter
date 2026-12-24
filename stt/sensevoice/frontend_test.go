package sensevoice

import (
	"errors"
	"math"
	"path/filepath"
	"testing"
)

// readTestCMVN 读取测试用的 CMVN 常量（与模型 metadata 中 neg_mean/inv_stddev 相同）。
func readTestCMVN(t *testing.T) (negMean, invStd []float32) {
	t.Helper()
	negMean = readRawF32(t, filepath.Join(testdataDir, "cmvn_neg_mean.f32"))
	invStd = readRawF32(t, filepath.Join(testdataDir, "cmvn_inv_stddev.f32"))
	if len(negMean) != 560 || len(invStd) != 560 {
		t.Fatalf("test CMVN dims: neg_mean=%d inv_stddev=%d (want 560/560)", len(negMean), len(invStd))
	}
	return negMean, invStd
}

// testFrontendRecognizer 构造一个只带前端所需字段的 Recognizer（不加载模型）。
func testFrontendRecognizer(t *testing.T) *Recognizer {
	t.Helper()
	negMean, invStd := readTestCMVN(t)
	return &Recognizer{meta: &senseVoiceMeta{
		vocabSize:        25055,
		lfrWindowSize:    7,
		lfrWindowShift:   6,
		melBins:          80,
		featDim:          560,
		normalizeSamples: false,
		negMean:          negMean,
		invStd:           invStd,
		blankID:          0,
		langIDs:          map[string]int32{"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12},
	}}
}

// TestFrontendMatchesKNFReference 用 0.5 s 合成音频对比 KNF 参考特征（fbank、LFR、CMVN）。
// 参考数据由 kaldi-native-fbank（与 sherpa-onnx 2.0.4 相同的 KNF 后端）生成，见 testdata/。
func TestFrontendMatchesKNFReference(t *testing.T) {
	pcm16 := readRawS16(t, filepath.Join(testdataDir, "tone_pcm.s16"))
	if len(pcm16) != 8000 {
		t.Fatalf("tone_pcm samples = %d, want 8000", len(pcm16))
	}
	pcm := make([]float32, len(pcm16))
	for i, v := range pcm16 {
		pcm[i] = float32(v) / 32768.0
	}

	// 1) fbank：直接喂 16-bit 量纲波形（normalize_samples=0 时前端会乘 32768）。
	wave := make([]float32, len(pcm16))
	for i, v := range pcm16 {
		wave[i] = float32(v)
	}
	fbank := defaultFrontend.computeFbank(wave)
	refFbank := readRawF32(t, filepath.Join(testdataDir, "tone_fbank.f32"))
	if want := 48 * 80; len(refFbank) != want {
		t.Fatalf("ref fbank len = %d, want %d", len(refFbank), want)
	}
	if len(fbank) != len(refFbank) {
		t.Fatalf("fbank len = %d, want %d", len(fbank), len(refFbank))
	}
	fbankMax, fbankMean := floatDiff(fbank, refFbank)
	t.Logf("tone fbank: max abs diff = %.3e, mean abs diff = %.3e (frames=48 dim=80)", fbankMax, fbankMean)
	if fbankMax > 2e-4 {
		t.Errorf("fbank max abs diff %.3e exceeds 2e-4", fbankMax)
	}

	// 2) LFR。
	lfr, frames := applyLFR(fbank, 48, 80, 7, 6)
	if frames != 8 {
		t.Fatalf("LFR frames = %d, want 8", frames)
	}
	refLFR := readRawF32(t, filepath.Join(testdataDir, "tone_lfr.f32"))
	if len(lfr) != len(refLFR) {
		t.Fatalf("LFR len = %d, want %d", len(lfr), len(refLFR))
	}
	lfrMax, lfrMean := floatDiff(lfr, refLFR)
	t.Logf("tone LFR:   max abs diff = %.3e, mean abs diff = %.3e (frames=8 dim=560)", lfrMax, lfrMean)
	if lfrMax > 2e-4 {
		t.Errorf("LFR max abs diff %.3e exceeds 2e-4", lfrMax)
	}

	// 3) CMVN 与完整 extractFeatures 路径。
	negMean, invStd := readTestCMVN(t)
	r := testFrontendRecognizer(t)
	feat, gotFrames, err := r.extractFeatures(pcm)
	if err != nil {
		t.Fatalf("extractFeatures: %v", err)
	}
	if gotFrames != 8 {
		t.Fatalf("extractFeatures frames = %d, want 8", gotFrames)
	}
	refFeat := readRawF32(t, filepath.Join(testdataDir, "tone_feat.f32"))
	if len(feat) != len(refFeat) {
		t.Fatalf("feat len = %d, want %d", len(feat), len(refFeat))
	}
	featMax, featMean := floatDiff(feat, refFeat)
	t.Logf("tone feat:  max abs diff = %.3e, mean abs diff = %.3e (frames=8 dim=560)", featMax, featMean)
	if featMax > 5e-4 {
		t.Errorf("frontend feat max abs diff %.3e exceeds 5e-4", featMax)
	}
	// 手工应用 CMVN 应得到同样结果（验证 extractFeatures 没有漏做/多做归一化）。
	manual := append([]float32(nil), lfr...)
	applyCMVN(manual, 560, negMean, invStd)
	if maxDiff, _ := floatDiff(manual, refFeat); maxDiff > 5e-4 {
		t.Errorf("manual CMVN max abs diff %.3e exceeds 5e-4", maxDiff)
	}
	if maxDiff, _ := floatDiff(manual, feat); maxDiff != 0 {
		t.Errorf("extractFeatures != manual CMVN (max diff %.3e)", maxDiff)
	}
}

// TestFrontendNormalizeSamples 验证 metadata normalize_samples=1 时不再乘 32768。
func TestFrontendNormalizeSamples(t *testing.T) {
	pcm16 := readRawS16(t, filepath.Join(testdataDir, "tone_pcm.s16"))
	raw := make([]float32, len(pcm16))
	for i, v := range pcm16 {
		raw[i] = float32(v) // 16-bit 量纲，配合 normalize_samples=true 直接进 fbank
	}
	r := testFrontendRecognizer(t)
	r.meta.normalizeSamples = true
	got, frames, err := r.extractFeatures(raw)
	if err != nil {
		t.Fatalf("extractFeatures(normalize=true): %v", err)
	}
	if frames != 8 {
		t.Fatalf("frames = %d, want 8", frames)
	}
	ref := readRawF32(t, filepath.Join(testdataDir, "tone_feat.f32"))
	if maxDiff, _ := floatDiff(got, ref); maxDiff > 5e-4 {
		t.Errorf("normalize_samples=true max abs diff %.3e exceeds 5e-4", maxDiff)
	}
}

// TestApplyLFR 验证 LFR 的帧数、边界 clamp 与窗口拼接顺序（与 sherpa ApplyLfr / FunASR apply_lfr 一致）。
func TestApplyLFR(t *testing.T) {
	in := []float32{0, 1, 2, 3, 4, 5} // 6 帧、1 维
	out, frames := applyLFR(in, 6, 1, 7, 6)
	if frames != 1 {
		t.Fatalf("frames = %d, want 1", frames)
	}
	want := []float32{0, 0, 0, 0, 1, 2, 3}
	if len(out) != len(want) {
		t.Fatalf("len = %d, want %d", len(out), len(want))
	}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("out[%d] = %v, want %v (out=%v)", i, out[i], want[i], out)
		}
	}

	in7 := []float32{0, 1, 2, 3, 4, 5, 6}
	out, frames = applyLFR(in7, 7, 1, 7, 6)
	if frames != 2 {
		t.Fatalf("frames = %d, want 2", frames)
	}
	want2 := []float32{3, 4, 5, 6, 6, 6, 6}
	if len(out) != 14 {
		t.Fatalf("len = %d, want 14", len(out))
	}
	for i := range want2 {
		if out[7+i] != want2[i] {
			t.Fatalf("frame1[%d] = %v, want %v", i, out[7+i], want2[i])
		}
	}

	// 多帧多窗口：帧数 = ceil(T/n)。
	_, frames = applyLFR(make([]float32, 10*3), 10, 3, 5, 2)
	if frames != 5 {
		t.Fatalf("frames = %d, want ceil(10/2)=5", frames)
	}
	// 非法参数返回空。
	if out, frames := applyLFR(in, 6, 1, 0, 6); out != nil || frames != 0 {
		t.Fatalf("expected nil/0 for invalid window, got len=%d frames=%d", len(out), frames)
	}
}

// TestInputValidation 验证音频长度/数值校验在不加载模型时也能工作。
func TestInputValidation(t *testing.T) {
	r := testFrontendRecognizer(t)
	if _, _, err := r.extractFeatures(nil); !errors.Is(err, ErrEmptyAudio) {
		t.Errorf("empty: got %v, want ErrEmptyAudio", err)
	}
	if _, _, err := r.extractFeatures(make([]float32, minAudioSamples-1)); !errors.Is(err, ErrAudioTooShort) {
		t.Errorf("short: got %v, want ErrAudioTooShort", err)
	}
	nanPCM := make([]float32, 800)
	nanPCM[123] = float32(math.NaN())
	if _, _, err := r.extractFeatures(nanPCM); !errors.Is(err, ErrInvalidPCM) {
		t.Errorf("NaN: got %v, want ErrInvalidPCM", err)
	}
	infPCM := make([]float32, 800)
	infPCM[0] = float32(math.Inf(1))
	if _, _, err := r.extractFeatures(infPCM); !errors.Is(err, ErrInvalidPCM) {
		t.Errorf("Inf: got %v, want ErrInvalidPCM", err)
	}
	// 恰好 400 个样本（25 ms）应产生 1 个 fbank 帧与 1 个 LFR 帧。
	if _, frames, err := r.extractFeatures(make([]float32, minAudioSamples)); err != nil || frames != 1 {
		t.Errorf("400 samples: frames=%d err=%v, want frames=1 nil", frames, err)
	}
}

// TestLanguageValidation 验证 Transcribe 的语言参数校验发生在模型推理之前。
func TestLanguageValidation(t *testing.T) {
	r := testFrontendRecognizer(t)
	if _, err := r.Transcribe(make([]float32, 800), TranscribeOptions{Language: "fr"}); !errors.Is(err, ErrInvalidLanguage) {
		t.Errorf("invalid language: got %v, want ErrInvalidLanguage", err)
	}
	// 合法语言 + 空音频 → 走到前端校验。
	if _, err := r.Transcribe(nil, TranscribeOptions{Language: "zh"}); !errors.Is(err, ErrEmptyAudio) {
		t.Errorf("valid language/empty audio: got %v, want ErrEmptyAudio", err)
	}
}

// TestFrontendZhReference 用真实 zh.wav 与既有 feat 文件对比完整 Go 前端输出（需要模型目录中的测试音频）。
// 参考特征来自 kaldi-native-fbank + sherpa 同款 LFR/CMVN（experiments/make_features.py，dither=0）。
func TestFrontendZhReference(t *testing.T) {
	dir := modelFileDir(t, "test_wavs/zh.wav")
	pcm, _ := readWAV(t, filepath.Join(dir, "test_wavs", "zh.wav"))
	ref := readFeatureBin(t, filepath.Join(testdataDir, "zh_feat_noitn.bin"))
	if ref.Frames != 93 || ref.Dim != 560 {
		t.Fatalf("unexpected reference shape %dx%d", ref.Frames, ref.Dim)
	}
	r := testFrontendRecognizer(t)
	feat, frames, err := r.extractFeatures(pcm)
	if err != nil {
		t.Fatalf("extractFeatures: %v", err)
	}
	if frames != ref.Frames {
		t.Fatalf("frames = %d, want %d", frames, ref.Frames)
	}
	maxDiff, meanDiff := floatDiff(feat, ref.Features)
	t.Logf("zh frontend vs KNF reference: max abs diff = %.3e, mean abs diff = %.3e (frames=%d dim=%d)", maxDiff, meanDiff, frames, ref.Dim)
	if maxDiff > 5e-4 {
		t.Errorf("zh frontend max abs diff %.3e exceeds 5e-4", maxDiff)
	}
}
