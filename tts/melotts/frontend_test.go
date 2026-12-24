package melotts

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// testModelDir 从 MELOTTS_MODEL_DIR 读取模型目录（含 lexicon.txt/tokens.txt/规则 FST）。
// 未设置或资产不存在时跳过，使 CI 无需下载 170MB 模型即可通过。
func testModelDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("MELOTTS_MODEL_DIR")
	if dir == "" {
		t.Skip("设置 MELOTTS_MODEL_DIR 后运行 MeloTTS 前端对照测试")
	}
	for _, name := range []string{"lexicon.txt", "tokens.txt", "date.fst", "number.fst", "phone.fst", "new_heteronym.fst"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Skipf("MELOTTS_MODEL_DIR=%s 缺少 %s: %v", dir, name, err)
		}
	}
	return dir
}

// TestFSTNormalizationMatchesKaldifst 用 kaldifst 生成的参考文本验证四个 OpenFST
// 规则链（默认 app 顺序）的逐字节输出。参考数据来自 sherpa 向量生成流程。
func TestFSTNormalizationMatchesKaldifst(t *testing.T) {
	dir := testModelDir(t)
	fe, err := NewFrontend(dir)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "fst_ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var refs []struct {
		Text   string `json:"text"`
		FSTAll string `json:"fst_all"`
	}
	if err := json.Unmarshal(raw, &refs); err != nil {
		t.Fatal(err)
	}
	for _, r := range refs {
		if got := fe.NormalizeText(r.Text); got != r.FSTAll {
			t.Errorf("NormalizeText(%q) = %q, want %q", r.Text, got, r.FSTAll)
		}
	}
}

// TestFrontendTokenizationMatchesSherpa 用 20 条单句向量验证完整的 x/tones（含
// AddBlank）与 sherpa-onnx 前端逐元素一致。
func TestFrontendTokenizationMatchesSherpa(t *testing.T) {
	dir := testModelDir(t)
	fe, err := NewFrontend(dir)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "frontend_ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var refs []struct {
		ID    string  `json:"id"`
		Text  string  `json:"text"`
		X     []int64 `json:"x"`
		Tones []int64 `json:"tones"`
	}
	if err := json.Unmarshal(raw, &refs); err != nil {
		t.Fatal(err)
	}
	for _, r := range refs {
		sents, err := fe.Tokenize(r.Text)
		if err != nil {
			t.Fatalf("%s: Tokenize(%q): %v", r.ID, r.Text, err)
		}
		if len(sents) != 1 {
			t.Fatalf("%s: Tokenize(%q) returned %d sentences, want 1", r.ID, r.Text, len(sents))
		}
		if !reflect.DeepEqual(sents[0].X, r.X) {
			t.Errorf("%s (%q): X mismatch\n got: %v\nwant: %v", r.ID, r.Text, sents[0].X, r.X)
		}
		if !reflect.DeepEqual(sents[0].XTones, r.Tones) {
			t.Errorf("%s (%q): tones mismatch\n got: %v\nwant: %v", r.ID, r.Text, sents[0].XTones, r.Tones)
		}
	}
}
