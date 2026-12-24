package sensevoice

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// --- 极简 protobuf 编码器（仅测试用）---

func pbVarint(v uint64) []byte {
	var b []byte
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func pbTag(field, wire int) []byte { return pbVarint(uint64(field)<<3 | uint64(wire)) }

func pbBytesField(field int, payload []byte) []byte {
	out := append(pbTag(field, 2), pbVarint(uint64(len(payload)))...)
	return append(out, payload...)
}

func pbStringEntry(k, v string) []byte {
	var b []byte
	b = append(b, pbBytesField(1, []byte(k))...)
	b = append(b, pbBytesField(2, []byte(v))...)
	return b
}

// TestParseONNXMetadataSynthetic 验证顶层 protobuf 扫描能跳过 graph 并取出 metadata_props。
func TestParseONNXMetadataSynthetic(t *testing.T) {
	var model []byte
	model = append(model, pbTag(1, 0)...)
	model = append(model, pbVarint(7)...) // ir_version
	model = append(model, pbBytesField(2, []byte("pytorch"))...)
	// 模拟巨大的 graph 字段（field 7），其中故意包含看似 metadata 内容的字节；必须被跳过。
	graph := append(pbBytesField(1, []byte("node")), pbBytesField(2, []byte("name"))...)
	graph = append(graph, pbBytesField(14, pbStringEntry("fake", "must-not-be-read"))...)
	model = append(model, pbBytesField(7, graph)...)
	model = append(model, pbBytesField(14, pbStringEntry("vocab_size", "25055"))...)
	model = append(model, pbBytesField(14, pbStringEntry("model_type", "sense_voice_ctc"))...)
	model = append(model, pbBytesField(14, pbStringEntry("comment", "iic/SenseVoiceSmall"))...)
	model = append(model, pbBytesField(14, pbStringEntry("with_itn", "14"))...)

	meta, err := parseONNXMetadata(model)
	if err != nil {
		t.Fatalf("parseONNXMetadata: %v", err)
	}
	if len(meta) != 4 {
		t.Fatalf("got %d metadata entries (%v), want 4", len(meta), meta)
	}
	if meta["fake"] != "" {
		t.Errorf("graph inner field 14 leaked into metadata: %q", meta["fake"])
	}
	if meta["vocab_size"] != "25055" || meta["model_type"] != "sense_voice_ctc" || meta["with_itn"] != "14" || meta["comment"] != "iic/SenseVoiceSmall" {
		t.Errorf("unexpected metadata: %v", meta)
	}

	// 截断/非法数据应报错。
	if _, err := parseONNXMetadata([]byte{0x72, 0x05, 0x01}); err == nil {
		t.Errorf("expected error for truncated length-delimited field")
	}
	if _, err := parseONNXMetadata([]byte{0x0b}); err == nil { // wire type 3 (group) 不支持
		t.Errorf("expected error for unsupported wire type")
	}
	if _, err := parseONNXMetadata([]byte{0x80}); err == nil {
		t.Errorf("expected error for truncated varint")
	}
}

// float32CSV 把 float32 切片格式化为 metadata 中的逗号列表（往返精度为 float32）。
func float32CSV(v []float32) string {
	parts := make([]string, len(v))
	for i, f := range v {
		parts[i] = strconv.FormatFloat(float64(f), 'g', -1, 32)
	}
	return strings.Join(parts, ",")
}

// testRawMeta 用测试 CMVN 构造一份完备的 SenseVoice metadata 字符串表。
func testRawMeta(t *testing.T) map[string]string {
	t.Helper()
	negMean, invStd := readTestCMVN(t)
	return map[string]string{
		"model_type":        "sense_voice_ctc",
		"version":           "2",
		"vocab_size":        "25055",
		"lfr_window_size":   "7",
		"lfr_window_shift":  "6",
		"normalize_samples": "0",
		"neg_mean":          float32CSV(negMean),
		"inv_stddev":        float32CSV(invStd),
		"lang_auto":         "0",
		"lang_zh":           "3",
		"lang_en":           "4",
		"lang_yue":          "7",
		"lang_ja":           "11",
		"lang_ko":           "12",
		"lang_nospeech":     "13",
		"with_itn":          "14",
		"without_itn":       "15",
		"comment":           "iic/SenseVoiceSmall",
	}
}

// TestParseSenseVoiceMeta 验证 metadata 字段解析与校验。
func TestParseSenseVoiceMeta(t *testing.T) {
	raw := testRawMeta(t)
	m, err := parseSenseVoiceMeta(raw)
	if err != nil {
		t.Fatalf("parseSenseVoiceMeta: %v", err)
	}
	if m.vocabSize != 25055 || m.lfrWindowSize != 7 || m.lfrWindowShift != 6 {
		t.Errorf("basic fields: vocab=%d lfr=(%d,%d)", m.vocabSize, m.lfrWindowSize, m.lfrWindowShift)
	}
	if m.melBins != 80 || m.featDim != 560 {
		t.Errorf("dims: mel=%d feat=%d, want 80/560", m.melBins, m.featDim)
	}
	if m.normalizeSamples {
		t.Errorf("normalizeSamples = true, want false")
	}
	if len(m.negMean) != 560 || len(m.invStd) != 560 {
		t.Errorf("CMVN dims: %d/%d", len(m.negMean), len(m.invStd))
	}
	refMean := readRawF32(t, filepath.Join(testdataDir, "cmvn_neg_mean.f32"))
	if maxDiff, _ := floatDiff(m.negMean, refMean); maxDiff != 0 {
		t.Errorf("neg_mean round-trip max diff = %v, want 0", maxDiff)
	}
	wantLang := map[string]int32{"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
	for k, want := range wantLang {
		if got := m.langIDs[k]; got != want {
			t.Errorf("langIDs[%q] = %d, want %d", k, got, want)
		}
	}
	if m.withITN != 14 || m.withoutITN != 15 || m.blankID != 0 {
		t.Errorf("withITN=%d withoutITN=%d blank=%d", m.withITN, m.withoutITN, m.blankID)
	}

	cases := []struct {
		name   string
		mutate func(map[string]string)
	}{
		{"missing vocab_size", func(m map[string]string) { delete(m, "vocab_size") }},
		{"bad vocab_size", func(m map[string]string) { m["vocab_size"] = "abc" }},
		{"wrong model_type", func(m map[string]string) { m["model_type"] = "paraformer" }},
		{"funasr nano comment", func(m map[string]string) { m["comment"] = "Fun-ASR Nano" }},
		{"even lfr window", func(m map[string]string) { m["lfr_window_size"] = "6" }},
		{"zero lfr shift", func(m map[string]string) { m["lfr_window_shift"] = "0" }},
		{"missing neg_mean", func(m map[string]string) { delete(m, "neg_mean") }},
		{"bad neg_mean", func(m map[string]string) { m["neg_mean"] = "1,,2" }},
		{"cmvn length mismatch", func(m map[string]string) { m["inv_stddev"] = "0.1,0.2" }},
		{"cmvn not divisible", func(m map[string]string) {
			m["neg_mean"] = "1,2,3,4,5"
			m["inv_stddev"] = "1,2,3,4,5"
		}},
		{"wrong feature dim", func(m map[string]string) {
			// 长度 558=6*93 -> mel=93（非 80），应拒绝。
			vals := make([]string, 558)
			for i := range vals {
				vals[i] = "0.1"
			}
			s := strings.Join(vals, ",")
			m["neg_mean"], m["inv_stddev"] = s, s
		}},
		{"missing lang_ko", func(m map[string]string) { delete(m, "lang_ko") }},
		{"invalid lang id", func(m map[string]string) { m["lang_en"] = "99" }},
		{"missing with_itn", func(m map[string]string) { delete(m, "with_itn") }},
		{"invalid without_itn", func(m map[string]string) { m["without_itn"] = "20" }},
		{"bad normalize_samples", func(m map[string]string) { m["normalize_samples"] = "yes" }},
		{"blank out of range", func(m map[string]string) { m["blank_id"] = "25055" }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := make(map[string]string, len(raw))
			for k, v := range raw {
				m[k] = v
			}
			tc.mutate(m)
			if _, err := parseSenseVoiceMeta(m); err == nil {
				t.Errorf("expected error, got nil")
			}
		})
	}

	// 可选字段：normalize_samples=1、blank_id=1 应被接受。
	opt := make(map[string]string, len(raw))
	for k, v := range raw {
		opt[k] = v
	}
	opt["normalize_samples"] = "1"
	opt["blank_id"] = "1"
	m, err = parseSenseVoiceMeta(opt)
	if err != nil {
		t.Fatalf("optional fields: %v", err)
	}
	if !m.normalizeSamples || m.blankID != 1 {
		t.Errorf("optional fields: normalize=%v blank=%d", m.normalizeSamples, m.blankID)
	}
}

// TestLoadTokens 验证 tokens.txt 解析（含带空格 symbol、重复/缺失/越界等错误）。
func TestLoadTokens(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
			t.Fatalf("write %s: %v", p, err)
		}
		return p
	}

	good := write("tokens.txt", "<unk> 0\n▁hello 1\nx y 2\n")
	toks, err := loadTokens(good, 3)
	if err != nil {
		t.Fatalf("loadTokens: %v", err)
	}
	if len(toks) != 3 || toks[0] != "<unk>" || toks[1] != "▁hello" || toks[2] != "x y" {
		t.Errorf("tokens = %q", toks)
	}

	// 带 CRLF 与空行。
	crlf := write("crlf.txt", "<unk> 0\r\n\r\n▁a 1\r\n")
	if toks, err := loadTokens(crlf, 2); err != nil || toks[1] != "▁a" {
		t.Errorf("CRLF tokens: %q err=%v", toks, err)
	}

	bad := []struct {
		name    string
		content string
		vocab   int
	}{
		{"duplicate id", "<unk> 0\n▁a 0\n", 2},
		{"missing id", "<unk> 0\n", 2},
		{"out of range", "<unk> 0\n▁a 2\n", 2},
		{"bad id", "<unk> 0\n▁a zz\n", 2},
		{"missing id column", "<unk> 0\n▁a\n", 2},
		{"zero vocab", "<unk> 0\n", 0},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			p := write("bad.txt", tc.content)
			if _, err := loadTokens(p, tc.vocab); err == nil {
				t.Errorf("expected error")
			}
		})
	}
	if _, err := loadTokens(filepath.Join(dir, "does-not-exist.txt"), 1); err == nil {
		t.Errorf("expected error for missing tokens file")
	}
}
