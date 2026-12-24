// 本文件负责从 .onnx 文件字节中提取 SenseVoice 的模型元数据（ModelProto.metadata_props），
// 并解析/校验本包所需的字段（LFR 参数、CMVN、语言与 ITN 的 token/embedding id 等）。
//
// 为什么自己解析而不是走 onnx 包：公开的 onnx.Session API 不暴露 metadata_props；
// 而完整反序列化 900 MB 级 ONNX 只为拿几条字符串代价太高。ONNX ModelProto 是标准
// protobuf，metadata_props 是顶层字段 14（repeated StringStringEntryProto），因此
// 这里只做顶层 wire 格式扫描：跳过巨大的 graph 字段（field 7），只解析 field 14。
// 仅使用标准库，不引入第三方依赖。
package sensevoice

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// parseONNXMetadata 从 .onnx 字节中提取 metadata_props（顶层字段 14）。
// 对无法识别的 wire type 或截断的数据返回错误；不校验 ONNX 语义。
func parseONNXMetadata(data []byte) (map[string]string, error) {
	meta := make(map[string]string)
	pos := 0
	for pos < len(data) {
		key, n, err := readUvarint(data[pos:])
		if err != nil {
			return nil, fmt.Errorf("onnx metadata: invalid protobuf tag at offset %d: %w", pos, err)
		}
		pos += n
		field := key >> 3
		wire := key & 7
		switch wire {
		case 0: // varint
			_, n, err := readUvarint(data[pos:])
			if err != nil {
				return nil, fmt.Errorf("onnx metadata: invalid varint field %d at offset %d: %w", field, pos, err)
			}
			pos += n
		case 1: // 64-bit
			if pos+8 > len(data) {
				return nil, fmt.Errorf("onnx metadata: truncated fixed64 field %d at offset %d", field, pos)
			}
			pos += 8
		case 2: // length-delimited
			l, n, err := readUvarint(data[pos:])
			if err != nil {
				return nil, fmt.Errorf("onnx metadata: invalid length for field %d at offset %d: %w", field, pos, err)
			}
			pos += n
			if l > uint64(len(data)-pos) {
				return nil, fmt.Errorf("onnx metadata: field %d length %d exceeds remaining %d bytes", field, l, len(data)-pos)
			}
			payload := data[pos : pos+int(l)]
			pos += int(l)
			if field == 14 {
				k, v, err := parseStringStringEntry(payload)
				if err != nil {
					return nil, fmt.Errorf("onnx metadata: invalid metadata_props entry: %w", err)
				}
				if k != "" {
					meta[k] = v
				}
			}
		case 5: // 32-bit
			if pos+4 > len(data) {
				return nil, fmt.Errorf("onnx metadata: truncated fixed32 field %d at offset %d", field, pos)
			}
			pos += 4
		default:
			return nil, fmt.Errorf("onnx metadata: unsupported protobuf wire type %d (field %d) at offset %d", wire, field, pos)
		}
	}
	return meta, nil
}

// readUvarint 读取一个 protobuf varint。
func readUvarint(b []byte) (uint64, int, error) {
	v, n := binary.Uvarint(b)
	if n == 0 {
		return 0, 0, fmt.Errorf("truncated varint")
	}
	if n < 0 {
		return 0, 0, fmt.Errorf("varint overflows 64 bits")
	}
	return v, n, nil
}

// parseStringStringEntry 解析 ONNX StringStringEntryProto：field 1=key，field 2=value。
func parseStringStringEntry(b []byte) (key, value string, err error) {
	pos := 0
	for pos < len(b) {
		tag, n, err := readUvarint(b[pos:])
		if err != nil {
			return "", "", err
		}
		pos += n
		field := tag >> 3
		wire := tag & 7
		if wire != 2 {
			// StringStringEntryProto 只有两个长度分隔字符串字段；其它 wire 类型直接报错。
			return "", "", fmt.Errorf("unexpected wire type %d for field %d", wire, field)
		}
		l, n, err := readUvarint(b[pos:])
		if err != nil {
			return "", "", err
		}
		pos += n
		if l > uint64(len(b)-pos) {
			return "", "", fmt.Errorf("string length %d exceeds remaining %d bytes", l, len(b)-pos)
		}
		s := string(b[pos : pos+int(l)])
		pos += int(l)
		switch field {
		case 1:
			key = s
		case 2:
			value = s
		}
	}
	return key, value, nil
}

// senseVoiceMeta 是从 ONNX metadata 解析并经校验的 SenseVoice 运行参数。
type senseVoiceMeta struct {
	raw              map[string]string
	vocabSize        int              // tokens.txt 的词表大小（如 25055）
	lfrWindowSize    int              // LFR 窗口 m（如 7）
	lfrWindowShift   int              // LFR 步长 n（如 6）
	melBins          int              // fbank 维度（SenseVoice 固定 80）
	featDim          int              // ONNX 输入维度 = melBins*lfrWindowSize（如 560）
	normalizeSamples bool             // true: 输入已在 [-1,1]；false: fbank 前乘 32768
	negMean          []float32        // CMVN 加性项（560 维）
	invStd           []float32        // CMVN 乘性项（560 维）
	langIDs          map[string]int32 // 语言名 -> language 查询 embedding id
	withITN          int32            // text_norm=withitn（带标点/数字 ITN）
	withoutITN       int32            // text_norm=woitn（纯文本）
	blankID          int32            // CTC blank id（默认 0）
}

// parseSenseVoiceMeta 解析并校验 SenseVoice metadata。
// 需要的关键字段：vocab_size、lfr_window_size、lfr_window_shift、neg_mean、inv_stddev、
// lang_auto/zh/en/yue/ja/ko、with_itn、without_itn；可选：normalize_samples（默认 0）、
// blank_id（默认 0）、model_type、comment。
func parseSenseVoiceMeta(raw map[string]string) (*senseVoiceMeta, error) {
	if raw == nil {
		return nil, fmt.Errorf("missing ONNX metadata")
	}
	m := &senseVoiceMeta{raw: raw, langIDs: make(map[string]int32)}

	if mt, ok := raw["model_type"]; ok && strings.TrimSpace(mt) != "" && strings.TrimSpace(mt) != "sense_voice_ctc" {
		return nil, fmt.Errorf("unsupported model_type %q (want sense_voice_ctc)", mt)
	}
	if c, ok := raw["comment"]; ok && strings.Contains(strings.ToLower(c), "nano") {
		return nil, fmt.Errorf("Fun-ASR Nano models are not supported by this package (comment=%q)", c)
	}

	var err error
	if m.vocabSize, err = metaInt(raw, "vocab_size", true, 0); err != nil {
		return nil, err
	}
	if m.vocabSize <= 0 {
		return nil, fmt.Errorf("invalid vocab_size %d", m.vocabSize)
	}

	if m.lfrWindowSize, err = metaInt(raw, "lfr_window_size", true, 0); err != nil {
		return nil, err
	}
	if m.lfrWindowSize <= 0 || m.lfrWindowSize%2 == 0 {
		return nil, fmt.Errorf("invalid lfr_window_size %d (must be a positive odd number)", m.lfrWindowSize)
	}
	if m.lfrWindowShift, err = metaInt(raw, "lfr_window_shift", true, 0); err != nil {
		return nil, err
	}
	if m.lfrWindowShift <= 0 {
		return nil, fmt.Errorf("invalid lfr_window_shift %d", m.lfrWindowShift)
	}

	norm, err := metaInt(raw, "normalize_samples", false, 0)
	if err != nil {
		return nil, err
	}
	m.normalizeSamples = norm != 0

	// CMVN：两个等长逗号分隔 float 列表，长度必须等于 featDim = 80*lfr_window_size。
	negMeanRaw, ok := raw["neg_mean"]
	if !ok || strings.TrimSpace(negMeanRaw) == "" {
		return nil, fmt.Errorf("missing metadata key neg_mean")
	}
	invStdRaw, ok := raw["inv_stddev"]
	if !ok || strings.TrimSpace(invStdRaw) == "" {
		return nil, fmt.Errorf("missing metadata key inv_stddev")
	}
	if m.negMean, err = parseFloat32CSV(negMeanRaw); err != nil {
		return nil, fmt.Errorf("neg_mean: %w", err)
	}
	if m.invStd, err = parseFloat32CSV(invStdRaw); err != nil {
		return nil, fmt.Errorf("inv_stddev: %w", err)
	}
	if len(m.negMean) != len(m.invStd) {
		return nil, fmt.Errorf("neg_mean (%d) and inv_stddev (%d) length mismatch", len(m.negMean), len(m.invStd))
	}
	if len(m.negMean)%m.lfrWindowSize != 0 {
		return nil, fmt.Errorf("CMVN length %d is not divisible by lfr_window_size %d", len(m.negMean), m.lfrWindowSize)
	}
	m.melBins = len(m.negMean) / m.lfrWindowSize
	if m.melBins != fbankNumMelBins {
		return nil, fmt.Errorf("unsupported mel feature dim %d (this package implements the SenseVoice 80-dim fbank)", m.melBins)
	}
	m.featDim = len(m.negMean)

	// 语言 embedding id：auto/zh/en/yue/ja/ko 必填。
	for _, lang := range []string{"auto", "zh", "en", "yue", "ja", "ko"} {
		id, err := metaInt(raw, "lang_"+lang, true, 0)
		if err != nil {
			return nil, err
		}
		if id < 0 || id > 15 {
			return nil, fmt.Errorf("invalid lang_%s=%d (expected embedding id in [0,15])", lang, id)
		}
		m.langIDs[lang] = int32(id)
	}
	if idRaw, ok := raw["lang_nospeech"]; ok {
		id, err := strconv.Atoi(strings.TrimSpace(idRaw))
		if err != nil || id < 0 || id > 15 {
			return nil, fmt.Errorf("invalid lang_nospeech=%q", idRaw)
		}
		m.langIDs["nospeech"] = int32(id)
	}

	withITN, err := metaInt(raw, "with_itn", true, 0)
	if err != nil {
		return nil, err
	}
	withoutITN, err := metaInt(raw, "without_itn", true, 0)
	if err != nil {
		return nil, err
	}
	if withITN < 0 || withITN > 15 || withoutITN < 0 || withoutITN > 15 {
		return nil, fmt.Errorf("invalid text_norm ids: with_itn=%d without_itn=%d", withITN, withoutITN)
	}
	m.withITN = int32(withITN)
	m.withoutITN = int32(withoutITN)

	blank, err := metaInt(raw, "blank_id", false, 0)
	if err != nil {
		return nil, err
	}
	if blank < 0 || blank >= m.vocabSize {
		return nil, fmt.Errorf("invalid blank_id %d (vocab_size=%d)", blank, m.vocabSize)
	}
	m.blankID = int32(blank)
	return m, nil
}

// metaInt 读取整数 metadata 字段。required=false 且字段缺失时返回 def。
func metaInt(raw map[string]string, key string, required bool, def int) (int, error) {
	s, ok := raw[key]
	if !ok || strings.TrimSpace(s) == "" {
		if required {
			return 0, fmt.Errorf("missing metadata key %s", key)
		}
		return def, nil
	}
	v, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0, fmt.Errorf("metadata %s=%q is not an integer: %w", key, s, err)
	}
	return v, nil
}

// parseFloat32CSV 解析逗号分隔的 float32 列表（例如 metadata 的 neg_mean）。
func parseFloat32CSV(s string) ([]float32, error) {
	parts := strings.Split(s, ",")
	out := make([]float32, 0, len(parts))
	for i, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			return nil, fmt.Errorf("empty value at index %d", i)
		}
		v, err := strconv.ParseFloat(p, 32)
		if err != nil {
			return nil, fmt.Errorf("index %d (%q): %w", i, p, err)
		}
		f := float32(v)
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			return nil, fmt.Errorf("index %d: non-finite value", i)
		}
		out = append(out, f)
	}
	return out, nil
}
