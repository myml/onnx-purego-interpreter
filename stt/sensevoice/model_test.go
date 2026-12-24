package sensevoice

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// checkResult 断言识别结果的文本、标签与 ITN 标记，并检查 Tokens/Timestamps 自洽。
func checkResult(t *testing.T, res Result, wantText, wantLang, wantEmo, wantEvent string, wantITN bool) {
	t.Helper()
	if res.Text != wantText {
		t.Errorf("Text = %q, want %q", res.Text, wantText)
	}
	if res.Language != wantLang || res.Emotion != wantEmo || res.Event != wantEvent {
		t.Errorf("tags: lang=%q emotion=%q event=%q, want %q/%q/%q", res.Language, res.Emotion, res.Event, wantLang, wantEmo, wantEvent)
	}
	if res.ITN != wantITN {
		t.Errorf("ITN = %v, want %v", res.ITN, wantITN)
	}
	if len(res.Tokens) != len(res.Timestamps) {
		t.Errorf("len(Tokens)=%d != len(Timestamps)=%d", len(res.Tokens), len(res.Timestamps))
	}
	// Text 应该等于 Tokens 拼接后去标签、去首尾空白的结果。
	joined := strings.TrimSpace(stripSpecialTags(strings.Join(res.Tokens, "")))
	if joined != res.Text {
		t.Errorf("Text = %q but join(Tokens) => %q", res.Text, joined)
	}
	for i := 1; i < len(res.Timestamps); i++ {
		if res.Timestamps[i] < res.Timestamps[i-1] {
			t.Errorf("Timestamps not non-decreasing at %d: %v", i, res.Timestamps)
			break
		}
	}
}

// runFeatureBin 直接使用预先计算好的特征（testdata 中的 feat_*.bin）执行解码，
// 绕过 Go 前端，以单独验证 tokenizer/CTC/query-field/ITN 处理与既有参考结果一致。
func runFeatureBin(t *testing.T, r *Recognizer, fb featureBin) Result {
	t.Helper()
	itn := fb.TextNorm == r.meta.withITN
	res, err := r.runFeatures(fb.Features, fb.Frames, fb.Language, fb.TextNorm, itn)
	if err != nil {
		t.Fatalf("runFeatures: %v", err)
	}
	return res
}

// TestResolveModelPath 验证 auto/fp32/int8/显式路径的选择逻辑（不加载模型）。
func TestResolveModelPath(t *testing.T) {
	dir := t.TempDir()
	fp32 := filepath.Join(dir, "model.onnx")
	int8 := filepath.Join(dir, "model.int8.onnx")

	// 两个都有：auto 优先 fp32。
	for _, p := range []string{fp32, int8} {
		if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	cases := []struct {
		sel        string
		wantPath   string
		wantFormat string
		wantErr    bool
	}{
		{"", fp32, "fp32", false},
		{"auto", fp32, "fp32", false},
		{"fp32", fp32, "fp32", false},
		{"model.onnx", fp32, "fp32", false},
		{"int8", int8, "int8", false},
		{"model.int8.onnx", int8, "int8", false},
		{"model.int8.onnx", int8, "int8", false},
		{"nope.onnx", "", "", true},
		{"nonsense", "", "", true},
	}
	for _, tc := range cases {
		p, f, err := resolveModelPath(dir, tc.sel)
		if tc.wantErr {
			if !errors.Is(err, ErrModelNotFound) {
				t.Errorf("selection %q: err=%v, want ErrModelNotFound", tc.sel, err)
			}
			continue
		}
		if err != nil || p != tc.wantPath || f != tc.wantFormat {
			t.Errorf("selection %q: got (%q,%q,%v), want (%q,%q,nil)", tc.sel, p, f, err, tc.wantPath, tc.wantFormat)
		}
	}

	// 只有 int8：auto 回退到 int8；显式 fp32 报错。
	if err := os.Remove(fp32); err != nil {
		t.Fatal(err)
	}
	if p, f, err := resolveModelPath(dir, "auto"); err != nil || p != int8 || f != "int8" {
		t.Errorf("auto with only int8: got (%q,%q,%v)", p, f, err)
	}
	if _, _, err := resolveModelPath(dir, "fp32"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("explicit fp32 with only int8: err=%v, want ErrModelNotFound", err)
	}
	// 自定义 .onnx 路径（相对 modelDir）。
	custom := filepath.Join(dir, "custom_int8.onnx")
	if err := os.WriteFile(custom, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if p, f, err := resolveModelPath(dir, "custom_int8.onnx"); err != nil || p != custom || f != "int8" {
		t.Errorf("custom path: got (%q,%q,%v)", p, f, err)
	}
	if _, _, err := resolveModelPath(dir, "custom_fp32.onnx"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("missing custom path: err=%v, want ErrModelNotFound", err)
	}
}

// TestNewErrors 验证缺少模型/非法参数时的错误（不加载模型）。
func TestNewErrors(t *testing.T) {
	empty := t.TempDir()
	if _, err := New("", Options{}); err == nil {
		t.Errorf("empty modelDir: expected error")
	}
	if _, err := New(filepath.Join(empty, "does-not-exist"), Options{}); err == nil {
		t.Errorf("missing modelDir: expected error")
	}
	if _, err := New(empty, Options{}); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("empty dir: err=%v, want ErrModelNotFound", err)
	}
	if _, err := New(empty, Options{Model: "int8"}); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("empty dir int8: err=%v, want ErrModelNotFound", err)
	}
	// 语种校验先于模型文件解析。
	if _, err := New(empty, Options{Language: "fr"}); !errors.Is(err, ErrInvalidLanguage) {
		t.Errorf("invalid language: err=%v, want ErrInvalidLanguage", err)
	}
	if _, err := New(empty, Options{Threads: -1}); err == nil {
		t.Errorf("negative Threads: expected error")
	}
}

// TestModelMetadataAndFormat 验证 fp32/int8 的加载、格式识别与 metadata。
// 模型缺失时对应子测试自动 Skip。
func TestModelMetadataAndFormat(t *testing.T) {
	refMean, refStd := readTestCMVN(t)
	for _, model := range []string{"fp32", "int8"} {
		t.Run(model, func(t *testing.T) {
			r := sharedRecognizer(t, model)
			if got := r.ModelFormat(); got != model {
				t.Errorf("ModelFormat() = %q, want %q", got, model)
			}
			wantBase := "model.onnx"
			if model == "int8" {
				wantBase = "model.int8.onnx"
			}
			if got := filepath.Base(r.ModelPath()); got != wantBase {
				t.Errorf("ModelPath base = %q, want %q", got, wantBase)
			}
			meta := r.Metadata()
			checks := map[string]string{
				"model_type":       "sense_voice_ctc",
				"vocab_size":       "25055",
				"lfr_window_size":  "7",
				"lfr_window_shift": "6",
				"with_itn":         "14",
				"without_itn":      "15",
				"comment":          "iic/SenseVoiceSmall",
			}
			for k, want := range checks {
				if got := meta[k]; got != want {
					t.Errorf("metadata[%q] = %q, want %q", k, got, want)
				}
			}
			for k, want := range map[string]string{"lang_auto": "0", "lang_zh": "3", "lang_en": "4", "lang_yue": "7", "lang_ja": "11", "lang_ko": "12"} {
				if got := meta[k]; got != want {
					t.Errorf("metadata[%q] = %q, want %q", k, got, want)
				}
			}
			if len(r.tokens) != 25055 {
				t.Errorf("loaded %d tokens, want 25055", len(r.tokens))
			}
			if r.tokens[0] != "<unk>" {
				t.Errorf("tokens[0] = %q, want <unk>", r.tokens[0])
			}
			if r.meta.featDim != 560 || r.meta.melBins != 80 {
				t.Errorf("dims: feat=%d mel=%d", r.meta.featDim, r.meta.melBins)
			}
			if maxDiff, _ := floatDiff(r.meta.negMean, refMean); maxDiff != 0 {
				t.Errorf("metadata neg_mean vs testdata max diff = %v", maxDiff)
			}
			if maxDiff, _ := floatDiff(r.meta.invStd, refStd); maxDiff != 0 {
				t.Errorf("metadata inv_stddev vs testdata max diff = %v", maxDiff)
			}
			// Metadata() 返回副本，修改它不影响 Recognizer。
			meta["vocab_size"] = "0"
			if got := r.Metadata()["vocab_size"]; got != "25055" {
				t.Errorf("Metadata() did not return a copy: vocab_size=%q", got)
			}
			d := r.DefaultTranscribeOptions()
			if d.Language != "auto" || d.ITN {
				t.Errorf("DefaultTranscribeOptions = %+v, want {auto false}", d)
			}
		})
	}
}

// TestFP32 用 fp32 模型做端到端验证：音频 -> Go 前端 -> 推理 -> 解码，
// 以及预计算 feat 文件 -> 推理 -> 解码。模型/音频缺失时 Skip。
func TestFP32(t *testing.T) {
	r := sharedRecognizer(t, "fp32")
	exp := loadExpected(t)
	dir := modelFileDir(t, "test_wavs/zh.wav")
	zhPCM, zh16 := readWAV(t, filepath.Join(dir, "test_wavs", "zh.wav"))
	if len(zh16) < exp.Zh2s.Samples {
		t.Fatalf("zh.wav too short: %d samples", len(zh16))
	}

	t.Run("zh-audio-noitn", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip full-length inference in -short mode")
		}
		res, err := r.Transcribe(zhPCM)
		if err != nil {
			t.Fatalf("Transcribe: %v", err)
		}
		checkResult(t, res, exp.Zh.Noitn, exp.Zh.Language, exp.Zh.Emotion, exp.Zh.Event, false)
		if len(res.Tokens) == 0 {
			t.Errorf("expected non-empty Tokens")
		}
	})

	t.Run("zh-audio-itn", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip full-length inference in -short mode")
		}
		res, err := r.Transcribe(zhPCM, TranscribeOptions{ITN: true})
		if err != nil {
			t.Fatalf("Transcribe(ITN): %v", err)
		}
		checkResult(t, res, exp.Zh.ITN, exp.Zh.Language, exp.Zh.Emotion, exp.Zh.Event, true)
		if !strings.Contains(res.Text, "9点") || !strings.Contains(res.Text, "5点") || !strings.HasSuffix(res.Text, "。") {
			t.Errorf("ITN text lacks expected digits/punctuation: %q", res.Text)
		}
	})

	t.Run("en-feature-bin", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip full-length inference in -short mode")
		}
		fb := readFeatureBin(t, filepath.Join(testdataDir, "en_feat_noitn.bin"))
		if fb.Frames != 119 || fb.Dim != 560 || fb.TextNorm != 15 {
			t.Fatalf("unexpected en feature header: %+v", fb)
		}
		res := runFeatureBin(t, r, fb)
		checkResult(t, res, exp.En.FP32Noitn, exp.En.Language, exp.En.Emotion, exp.En.Event, false)
	})

	t.Run("zh-2s-feature-bin", func(t *testing.T) {
		fb := readFeatureBin(t, filepath.Join(testdataDir, "zh_feat_2s.bin"))
		if fb.Frames != 33 || fb.Dim != 560 || fb.TextNorm != 15 {
			t.Fatalf("unexpected zh_2s feature header: %+v", fb)
		}
		res := runFeatureBin(t, r, fb)
		checkResult(t, res, exp.Zh2s.Noitn, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, false)
	})

	t.Run("int16-2s", func(t *testing.T) {
		// 不传 TranscribeOptions：使用 Recognizer 默认（auto, ITN=false）。
		res, err := r.TranscribeInt16(zh16[:exp.Zh2s.Samples])
		if err != nil {
			t.Fatalf("TranscribeInt16: %v", err)
		}
		checkResult(t, res, exp.Zh2s.Noitn, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, false)
	})

	t.Run("language-override-zh", func(t *testing.T) {
		// 显式 language=zh 的按次覆盖：模型在 2s 截断边界多输出一个“早”字（ORT 也如此）。
		// 这说明 language hint 会改变边界解码结果；生产建议保持 auto。期望值见 expected.json。
		res, err := r.Transcribe(zhPCM[:exp.Zh2s.Samples], TranscribeOptions{Language: "zh"})
		if err != nil {
			t.Fatalf("Transcribe(Language=zh): %v", err)
		}
		checkResult(t, res, exp.Zh2s.NoitnLangZh, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, false)
	})

	t.Run("concurrency-serialized", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip concurrency inference in -short mode")
		}
		const n = 2
		results := make([]Result, n)
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				results[i], errs[i] = r.Transcribe(zhPCM[:exp.Zh2s.Samples])
			}(i)
		}
		wg.Wait()
		for i := 0; i < n; i++ {
			if errs[i] != nil {
				t.Fatalf("goroutine %d: %v", i, errs[i])
			}
			checkResult(t, results[i], exp.Zh2s.Noitn, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, false)
		}
	})
}

// TestInt8 验证 int8 模型路径：int8 有可观测质量差异（en gold->code），
// 且应保持与 fp32 相同的中文结果、ITN 行为与默认 ITN 配置。
// int8 模型缺失时 Skip。
func TestInt8(t *testing.T) {
	r := sharedRecognizer(t, "int8")
	exp := loadExpected(t)

	t.Run("en-feature-bin", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip full-length inference in -short mode")
		}
		fb := readFeatureBin(t, filepath.Join(testdataDir, "en_feat_noitn.bin"))
		res := runFeatureBin(t, r, fb)
		checkResult(t, res, exp.En.Int8Noitn, exp.En.Language, exp.En.Emotion, exp.En.Event, false)
		if strings.Contains(res.Text, "gold") {
			t.Errorf("int8 unexpectedly produced gold: %q", res.Text)
		}
	})

	t.Run("zh-itn-feature-bin", func(t *testing.T) {
		if testing.Short() {
			t.Skip("skip full-length inference in -short mode")
		}
		fb := readFeatureBin(t, filepath.Join(testdataDir, "zh_feat_itn.bin"))
		if fb.TextNorm != 14 || fb.Frames != 93 {
			t.Fatalf("unexpected zh_itn feature header: %+v", fb)
		}
		res := runFeatureBin(t, r, fb)
		checkResult(t, res, exp.Zh.ITN, exp.Zh.Language, exp.Zh.Emotion, exp.Zh.Event, true)
	})

	t.Run("default-itn-configurable", func(t *testing.T) {
		dir := modelFileDir(t, "model.int8.onnx")
		rITN, err := New(dir, Options{Model: "int8", Language: "auto", ITN: true})
		if err != nil {
			t.Fatalf("New(ITN=true): %v", err)
		}
		d := rITN.DefaultTranscribeOptions()
		if d.Language != "auto" || !d.ITN {
			t.Fatalf("DefaultTranscribeOptions = %+v, want {auto true}", d)
		}
		if got := rITN.ModelFormat(); got != "int8" {
			t.Errorf("ModelFormat = %q", got)
		}

		dirZh := modelFileDir(t, "test_wavs/zh.wav")
		zhPCM, _ := readWAV(t, filepath.Join(dirZh, "test_wavs", "zh.wav"))
		// 不传 TranscribeOptions：使用 New 时的默认 ITN=true。
		res, err := rITN.Transcribe(zhPCM[:exp.Zh2s.Samples])
		if err != nil {
			t.Fatalf("Transcribe(default ITN): %v", err)
		}
		checkResult(t, res, exp.Zh2s.ITN, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, true)

		// 按次覆盖 ITN=false 应恢复 woitn 文本。
		resNoITN, err := rITN.Transcribe(zhPCM[:exp.Zh2s.Samples], TranscribeOptions{ITN: false})
		if err != nil {
			t.Fatalf("Transcribe(ITN=false override): %v", err)
		}
		checkResult(t, resNoITN, exp.Zh2s.Noitn, exp.Zh2s.Language, exp.Zh2s.Emotion, exp.Zh2s.Event, false)
	})
}

// TestAutoSelection 验证 New(..., Model="auto") 在两种模型都存在时选择 fp32（质量优先）。
func TestAutoSelection(t *testing.T) {
	dir := modelFileDir(t, "model.onnx")
	r, err := New(dir, Options{Model: "auto"})
	if err != nil {
		t.Fatalf("New(auto): %v", err)
	}
	if r.ModelFormat() != "fp32" {
		t.Errorf("auto selected %q, want fp32 when both files exist", r.ModelFormat())
	}
}
