// 本文件提供长音频（>10 s）的分段识别：stt/vad 负责切成 ≤ MaxSegmentSeconds 的段，
// 本文件对每段调用 Recognizer.Transcribe 并聚合文本/标签/tokens/时间戳。
//
// 设计约束：
//   - 短音频（≤ MaxSegmentSeconds，默认 10 s）与关闭分段（vad.Config.Disabled）时，
//     Vad.Split 返回整段 [0,len)，这里只调用一次 Recognizer.Transcribe，结果与直接调用
//     Recognizer.Transcribe 完全一致（Text/Tokens/Timestamps/标签/ITN 均不变）——保证 2 s 等
//     既有行为/测试不受影响。
//   - 长音频：分段识别，每段独立解码（模型上下文不跨段）；文本按段拼接（中文/日文直接拼接，
//     英文/韩文等词间加空格；见 joinSegmentTexts），聚合 Tokens 与绝对时间戳（段起点 + 段内
//     时间戳）。边界处可能出现个别字词/空格差异，属于分段识别的已知权衡。
//   - 长音频若被 VAD/能量判定为纯静音（无段），不调用 ASR，返回空文本（ITN 反映选项）。
//   - 识别失败时整个调用失败（带段下标/区间）；不会静默丢弃某段。
package sensevoice

import (
	"errors"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

// LongSegment 是长音频识别中的一段及其识别结果。
// Start/End 是原始 16 kHz PCM 的样本下标（半开区间，包含 vad 加的 padding）。
type LongSegment struct {
	Start  int
	End    int
	Result Result
}

// DurationSeconds 返回该段音频时长（秒）。
func (s LongSegment) DurationSeconds() float64 {
	return float64(s.End-s.Start) / float64(SampleRate)
}

// LongResult 是长音频识别结果：嵌入的 Result 是聚合结果（Text 为各段文本拼接，Tokens 为
// 各段 token 顺序拼接，Timestamps 为绝对时间（段起点+段内偏移），Language/Emotion/Event
// 取第一个非空值，ITN 取选项/默认值），Segments 保存每段明细。
//
// 与直接调用 Recognizer.Transcribe 的差异：
//   - 当音频被分成多段时，Text 是各段 Text 的智能拼接（中文直接拼；英文/韩文词间补空格）；
//     Tokens 是各段 token 的顺序拼接，边界处补的空格不会出现在 Tokens 中；时间戳为近似值
//     （段内 CTC 帧时间 + 段起点），分段边界处的精度约 60 ms。
//   - 短音频/关闭分段时 Segments 只有一项 [0,len)，聚合 Result 与直接调用完全一致。
type LongResult struct {
	Result
	Segments  []LongSegment
	Segmented bool // true 表示实际分成多段（len(Segments) > 1）
}

// segmentTranscriber 抽象单段识别，便于不加载模型做 LongTranscriber 单元测试。
type segmentTranscriber interface {
	Transcribe(pcm []float32, opts ...TranscribeOptions) (Result, error)
}

// LongTranscriber 是可复用的长音频识别器：持有一个 Recognizer 与一个 vad.Segmenter。
// 并发调用安全性与 Recognizer 相同（内部串行化模型调用；VAD 调用由 Segmenter 串行化）。
type LongTranscriber struct {
	rec segmentTranscriber
	seg *vad.Segmenter
	cfg vad.Config
}

// NewLongTranscriber 用识别器与分段配置创建长音频识别器，并加载（可选的）Silero VAD 模型。
// cfg.VADModelPath 为空则使用能量分段；可用 vad.DiscoverModelPath(sensevoiceDir) 自动查找。
// 非 StrictVAD 下 VAD 加载失败会回退能量分段（通过 SegmentationInfo/VADError 可见）。
func NewLongTranscriber(rec *Recognizer, cfg vad.Config) (*LongTranscriber, error) {
	if rec == nil {
		return nil, errors.New("sensevoice: nil recognizer")
	}
	seg, err := vad.NewSegmenter(cfg)
	if err != nil {
		return nil, fmt.Errorf("sensevoice: long audio segmenter: %w", err)
	}
	return &LongTranscriber{rec: rec, seg: seg, cfg: cfg}, nil
}

// SegmentationInfo 返回底层分段器的运行模式（是否加载 VAD、VAD 错误、最大段长等）。
func (t *LongTranscriber) SegmentationInfo() vad.Info {
	if t == nil || t.seg == nil {
		return vad.Info{}
	}
	return t.seg.Info()
}

// Transcribe 识别任意长度 16 kHz 单声道 PCM（[-1,1)）：
//   - 短音频（≤ MaxSegmentSeconds）/关闭分段：等价于 Recognizer.Transcribe（结果不变）；
//   - 长音频：分段识别并聚合（见 LongResult 说明）。
//
// TranscribeOptions 语义与 Recognizer.Transcribe 相同（每段使用相同语言/ITN 选项）。
func (t *LongTranscriber) Transcribe(pcm []float32, opts ...TranscribeOptions) (LongResult, error) {
	if t == nil || t.rec == nil || t.seg == nil {
		return LongResult{}, errors.New("sensevoice: nil long transcriber")
	}
	if len(pcm) == 0 {
		// 与 Recognizer.Transcribe 一致：空音频返回 ErrEmptyAudio，不能当作"长静音"返回空文本。
		if _, err := t.rec.Transcribe(pcm, opts...); err != nil {
			return LongResult{}, err
		}
		return LongResult{}, ErrEmptyAudio
	}
	segs, err := t.seg.Split(pcm)
	if err != nil {
		return LongResult{}, fmt.Errorf("sensevoice: long audio segmentation: %w", err)
	}
	if len(segs) == 0 {
		// 长音频被 VAD/能量判定为静音（或没有可识别内容）：不调用 ASR。
		res := LongResult{}
		res.ITN = t.effectiveITN(opts)
		return res, nil
	}
	parts := make([]Result, 0, len(segs))
	for i, s := range segs {
		if s.Start < 0 || s.End > len(pcm) || s.Start >= s.End {
			return LongResult{}, fmt.Errorf("sensevoice: internal segment %d out of range: [%d,%d) len=%d", i, s.Start, s.End, len(pcm))
		}
		r, err := t.rec.Transcribe(pcm[s.Start:s.End], opts...)
		if err != nil {
			return LongResult{}, fmt.Errorf("sensevoice: segment %d [%d,%d) (%.2f–%.2fs): %w",
				i, s.Start, s.End, float64(s.Start)/SampleRate, float64(s.End)/SampleRate, err)
		}
		parts = append(parts, r)
	}
	return aggregateLongResult(parts, segs), nil
}

// TranscribeInt16 是 int16 PCM 的便捷入口（按 /32768 转 float32 后走 Transcribe）。
func (t *LongTranscriber) TranscribeInt16(pcm []int16, opts ...TranscribeOptions) (LongResult, error) {
	f := make([]float32, len(pcm))
	for i, v := range pcm {
		f[i] = float32(v) / 32768.0
	}
	return t.Transcribe(f, opts...)
}

// effectiveITN 在无分段（纯静音长音频）时确定 ITN 标记，语义与 Recognizer.Transcribe 一致。
func (t *LongTranscriber) effectiveITN(opts []TranscribeOptions) bool {
	itn := false
	if r, ok := t.rec.(*Recognizer); ok && r != nil {
		itn = r.defaultITN
	}
	for _, o := range opts {
		itn = o.ITN
	}
	return itn
}

// aggregateLongResult 把各段结果聚合成 LongResult（parts[i] 对应 segs[i]）。
func aggregateLongResult(parts []Result, segs []vad.Segment) LongResult {
	out := LongResult{Segmented: len(segs) > 1}
	if len(parts) == 0 || len(parts) != len(segs) {
		return out
	}
	out.ITN = parts[0].ITN
	texts := make([]string, 0, len(parts))
	for i, r := range parts {
		texts = append(texts, r.Text)
		if out.Language == "" {
			out.Language = r.Language
		}
		if out.Emotion == "" {
			out.Emotion = r.Emotion
		}
		if out.Event == "" {
			out.Event = r.Event
		}
		out.Tokens = append(out.Tokens, r.Tokens...)
		offset := float64(segs[i].Start) / float64(SampleRate)
		for _, ts := range r.Timestamps {
			out.Timestamps = append(out.Timestamps, offset+ts)
		}
		out.Segments = append(out.Segments, LongSegment{
			Start:  segs[i].Start,
			End:    segs[i].End,
			Result: r,
		})
	}
	out.Text = joinSegmentTexts(texts)
	return out
}

// joinSegmentTexts 拼接各段识别文本（每段先 TrimSpace，空段跳过）：
//   - 两侧都是"用空格分词"的文字（拉丁/西里尔/希腊/韩文等字母与数字）时补一个空格；
//   - 前一段以 ASCII 句读（.,!?;:）结尾且后一段以这类文字开头时补一个空格；
//   - 中文/日文（CJK 表意文字、平假名、片假名）与相邻文字之间不补空格；
//   - 其它情况直接拼接（如 "9"+"点" → "9点"；中文+英文 "我用"+"iPhone" → "我用iPhone"）。
//
// 该规则覆盖中/英/韩/日的主要场景；分段边界位于空格/标点/词中时可能与整段识别有细微差异，
// 这是分段识别的固有取舍（模型不跨段保持上下文）。
func joinSegmentTexts(parts []string) string {
	var b strings.Builder
	var last rune
	hasLast := false
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		first, _ := utf8.DecodeRuneInString(p)
		if hasLast && needsSpaceBetween(last, first) {
			b.WriteByte(' ')
		}
		b.WriteString(p)
		r, _ := utf8.DecodeLastRuneInString(p)
		last = r
		hasLast = true
	}
	return b.String()
}

// needsSpaceBetween 判断拼接两段文本时是否需要补一个空格（见 joinSegmentTexts）。
func needsSpaceBetween(prevLast, nextFirst rune) bool {
	if unicode.IsSpace(prevLast) || unicode.IsSpace(nextFirst) {
		return false
	}
	if isSpacingScript(prevLast) && isSpacingScript(nextFirst) {
		return true
	}
	switch prevLast {
	case '.', ',', '!', '?', ';', ':':
		return isSpacingScript(nextFirst)
	}
	return false
}

// isSpacingScript 判断该字符是否属于"词之间用空格分隔"的文字（拉丁/西里尔/希腊/Hangul 等）；
// 中日文字与标点/符号返回 false。
func isSpacingScript(r rune) bool {
	if !(unicode.IsLetter(r) || unicode.IsDigit(r)) {
		return false
	}
	return !isNoSpaceScript(r)
}

// isNoSpaceScript 判断是否为不使用词间空格的中日文字（CJK 表意文字、平假名、片假名）。
func isNoSpaceScript(r rune) bool {
	switch {
	case r >= 0x4E00 && r <= 0x9FFF: // CJK Unified Ideographs
		return true
	case r >= 0x3400 && r <= 0x4DBF: // CJK Extension A
		return true
	case r >= 0x20000 && r <= 0x2EBEF: // CJK Extension B–F
		return true
	case r >= 0xF900 && r <= 0xFAFF: // CJK Compatibility Ideographs
		return true
	case r >= 0x3040 && r <= 0x309F: // Hiragana
		return true
	case r >= 0x30A0 && r <= 0x30FF: // Katakana
		return true
	case r >= 0x31F0 && r <= 0x31FF: // Katakana Phonetic Extensions
		return true
	}
	return false
}
