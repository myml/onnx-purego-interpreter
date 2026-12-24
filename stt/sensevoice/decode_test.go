package sensevoice

import (
	"math"
	"strings"
	"testing"
)

// fakeTokens 是与测试 logits 配套的 16 词元小词表。
func fakeTokens() []string {
	return []string{
		"<unk>",        // 0: blank
		"<s>",          // 1
		"</s>",         // 2
		"<|zh|>",       // 3
		"<|NEUTRAL|>",  // 4
		"<|Speech|>",   // 5
		"<|woitn|>",    // 6
		"▁hello",       // 7
		"▁world",       // 8
		"<|Laughter|>", // 9
		"▁ok",          // 10
		"▁a",           // 11
		"▁b",           // 12
		"▁c",           // 13
		"▁d",           // 14
		"▁e",           // 15
	}
}

// fakeRecognizer 返回只用于解码单元测试的 Recognizer（不加载会话）。
func fakeRecognizer() *Recognizer {
	return &Recognizer{
		tokens: fakeTokens(),
		meta: &senseVoiceMeta{
			vocabSize:      16,
			blankID:        0,
			lfrWindowShift: 6,
		},
	}
}

// makeLogits 构造 [frames, vocab] 的 logits：默认所有类别 -1（argmax=0=blank），
// picks 指定帧的 argmax 类别为 10。picks 的 key 是帧号，value 是 token id。
func makeLogits(frames, vocab int, picks map[int]int) []float32 {
	data := make([]float32, frames*vocab)
	for i := range data {
		data[i] = -1
	}
	for f, id := range picks {
		if f < 0 || f >= frames || id < 0 || id >= vocab {
			panic("makeLogits: pick out of range")
		}
		data[f*vocab+id] = 10
	}
	return data
}

// TestDecodeCTC 覆盖 CTC 贪心（去重/blank/前 4 个 query field/▁ 替换/标签删除/时间戳）。
func TestDecodeCTC(t *testing.T) {
	r := fakeRecognizer()

	// frames: 0:zh,1:NEUTRAL,2:Speech,3:woitn,4:hello,5:hello(重复),6:blank,7:world,8:Laughter,9:ok
	logits := makeLogits(10, 16, map[int]int{
		0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 7, 7: 8, 8: 9, 9: 10,
	})
	res, err := r.decode(logits, 10, false)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if res.Text != "hello world ok" {
		t.Errorf("Text = %q, want %q", res.Text, "hello world ok")
	}
	if res.Language != "zh" || res.Emotion != "NEUTRAL" || res.Event != "Speech" {
		t.Errorf("tags = lang:%q emo:%q event:%q", res.Language, res.Emotion, res.Event)
	}
	if res.ITN {
		t.Errorf("ITN = true, want false")
	}
	wantTokens := []string{" hello", " world", "<|Laughter|>", " ok"}
	if len(res.Tokens) != len(wantTokens) {
		t.Fatalf("Tokens = %q, want %q", res.Tokens, wantTokens)
	}
	for i := range wantTokens {
		if res.Tokens[i] != wantTokens[i] {
			t.Errorf("Tokens[%d] = %q, want %q", i, res.Tokens[i], wantTokens[i])
		}
	}
	wantTS := []float64{0, 0.18, 0.24, 0.30}
	if len(res.Timestamps) != len(wantTS) {
		t.Fatalf("Timestamps = %v, want %v", res.Timestamps, wantTS)
	}
	for i := range wantTS {
		if math.Abs(res.Timestamps[i]-wantTS[i]) > 1e-9 {
			t.Errorf("Timestamps[%d] = %v, want %v", i, res.Timestamps[i], wantTS[i])
		}
	}

	// blank 之后相同 token 可以再次出现；ITN 标记透传。
	logits = makeLogits(10, 16, map[int]int{
		0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 6: 8, 7: 8, 9: 7,
	})
	res, err = r.decode(logits, 10, true)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if res.Text != "hello world hello" {
		t.Errorf("Text = %q, want %q", res.Text, "hello world hello")
	}
	if !res.ITN {
		t.Errorf("ITN = false, want true")
	}
	wantTS2 := []float64{0, 0.12, 0.30}
	for i := range wantTS2 {
		if math.Abs(res.Timestamps[i]-wantTS2[i]) > 1e-9 {
			t.Errorf("Timestamps[%d] = %v, want %v", i, res.Timestamps[i], wantTS2[i])
		}
	}
}

// TestDecodeQueryFieldHandling 验证不足/恰好 4 个 query token 时不输出文本、且不 panic。
func TestDecodeQueryFieldHandling(t *testing.T) {
	r := fakeRecognizer()

	// 只有 3 个 query token：Language/Emotion/Event 有值，但没有正文。
	logits := makeLogits(3, 16, map[int]int{0: 3, 1: 4, 2: 5})
	res, err := r.decode(logits, 3, false)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if res.Text != "" || len(res.Tokens) != 0 || res.Language != "zh" || res.Emotion != "NEUTRAL" || res.Event != "Speech" {
		t.Errorf("3-token result = %+v", res)
	}

	// 恰好 4 个 query token：文本为空。
	logits = makeLogits(4, 16, map[int]int{0: 3, 1: 4, 2: 5, 3: 6})
	res, err = r.decode(logits, 4, false)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if res.Text != "" || len(res.Tokens) != 0 || res.Language != "zh" {
		t.Errorf("4-token result = %+v", res)
	}

	// 全 blank：空结果。
	logits = makeLogits(5, 16, nil)
	res, err = r.decode(logits, 5, false)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if res.Text != "" || res.Language != "" || len(res.Tokens) != 0 || len(res.Timestamps) != 0 {
		t.Errorf("blank result = %+v", res)
	}

	// 形状/长度错误。
	if _, err := r.decode(make([]float32, 10), 3, false); err == nil {
		t.Errorf("expected error for length mismatch")
	}
	if _, err := r.decode(nil, 0, false); err == nil {
		t.Errorf("expected error for zero frames")
	}
}

// TestStripHelpers 验证 <|...|> 与 ▁ 相关后处理辅助函数。
func TestStripHelpers(t *testing.T) {
	cases := []struct{ in, want string }{
		{"plain", "plain"},
		{"a<|x|>b", "ab"},
		{"<|zh|>你好<|HAPPY|>", "你好"},
		{"a<|unclosed", "a<|unclosed"},
		{"<|a|><|b|>", ""},
		{"x<|a|>y<|b|>z", "xyz"},
	}
	for _, tc := range cases {
		if got := stripSpecialTags(tc.in); got != tc.want {
			t.Errorf("stripSpecialTags(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	tagCases := []struct{ in, want string }{
		{"<|zh|>", "zh"},
		{"<|NEUTRAL|>", "NEUTRAL"},
		{"NEUTRAL", "NEUTRAL"},
		{"", ""},
		{" <|en|> ", "en"},
		{"<|a", "<|a"},
	}
	for _, tc := range tagCases {
		if got := stripAngleTag(tc.in); got != tc.want {
			t.Errorf("stripAngleTag(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	// ▁ -> 空格（解码 Tokens/Text 使用）。
	if got := strings.ReplaceAll("▁hello▁world", "\u2581", " "); got != " hello world" {
		t.Errorf("▁ mapping = %q", got)
	}
}
