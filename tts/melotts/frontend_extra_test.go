package melotts

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestFSTNormalizationRuleMatrix 验证四个规则 FST 在 7 种组合（app 顺序、单规则、
// 禁用与 phone-first 顺序）下对 14 条文本的输出与 kaldifst oracle 逐字节一致。
func TestFSTNormalizationRuleMatrix(t *testing.T) {
	dir := testModelDir(t)
	fe, err := NewFrontend(dir)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "fst_rules_ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var refs []struct {
		Text    string   `json:"text"`
		Ruleset string   `json:"ruleset"`
		Rules   []string `json:"rules"`
		Want    string   `json:"want"`
	}
	if err := json.Unmarshal(raw, &refs); err != nil {
		t.Fatal(err)
	}
	loaded := map[string]*openFST{}
	rules := make([]*openFST, 0)
	for _, r := range refs {
		rules = rules[:0]
		for _, name := range r.Rules {
			f, ok := loaded[name]
			if !ok {
				f, err = loadOpenFST(filepath.Join(dir, name))
				if err != nil {
					t.Fatalf("load %s: %v", name, err)
				}
				loaded[name] = f
			}
			rules = append(rules, f)
		}
		fe.rules = rules
		if got := fe.NormalizeText(r.Text); got != r.Want {
			t.Errorf("NormalizeText(%q) [%s] = %q, want %q", r.Text, r.Ruleset, got, r.Want)
		}
	}
}

// TestFrontendTokenizationMultiSentence 验证多句文本的句切与逐句 x/tones（含
// AddBlank）与 sherpa-onnx 一致，覆盖中文标点替换、英文逗号、冒号与引号等场景。
func TestFrontendTokenizationMultiSentence(t *testing.T) {
	dir := testModelDir(t)
	fe, err := NewFrontend(dir)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "frontend_multi_ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var refs []struct {
		ID        string `json:"id"`
		Text      string `json:"text"`
		Sentences []struct {
			L     int     `json:"L"`
			X     []int64 `json:"x"`
			Tones []int64 `json:"tones"`
		} `json:"sentences"`
	}
	if err := json.Unmarshal(raw, &refs); err != nil {
		t.Fatal(err)
	}
	for _, r := range refs {
		sents, err := fe.Tokenize(r.Text)
		if err != nil {
			t.Fatalf("%s: Tokenize(%q): %v", r.ID, r.Text, err)
		}
		if len(sents) != len(r.Sentences) {
			t.Errorf("%s (%q): got %d sentences, want %d", r.ID, r.Text, len(sents), len(r.Sentences))
			continue
		}
		for i, want := range r.Sentences {
			got := sents[i]
			if len(got.X) != want.L || len(got.XTones) != want.L {
				t.Errorf("%s sentence %d (%q): got len X=%d tones=%d, want %d", r.ID, i, got.Text, len(got.X), len(got.XTones), want.L)
				continue
			}
			if !reflect.DeepEqual(got.X, want.X) {
				t.Errorf("%s sentence %d (%q): X mismatch\n got: %v\nwant: %v", r.ID, i, got.Text, got.X, want.X)
			}
			if !reflect.DeepEqual(got.XTones, want.Tones) {
				t.Errorf("%s sentence %d (%q): tones mismatch\n got: %v\nwant: %v", r.ID, i, got.Text, got.XTones, want.Tones)
			}
		}
	}
}
