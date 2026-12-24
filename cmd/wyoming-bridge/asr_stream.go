package main

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"io"
	"log"
	"math"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

// 流式 ASR 会话：浏览器持续上传 16 kHz/单声道/16-bit PCM 块，后端用在线 VAD 按
// 静音边界（或最大段长）切出稳定段，再调用现有 SenseVoice/LongTranscriber。
// 这与“前端固定每 2 秒切”不同：切点来自 VAD/静音，且同一段内不会强制截断。
const (
	maxASRStreamBytes      = 60 * 16000 * 2 // 60s PCM16
	maxASRStreamChunkBytes = 64 << 10
	maxASRStreamSessions   = 8
	asrStreamIdleTTL       = 2 * time.Minute
	// 流式分段会因边界丢失/多出个别字；≤20s 的音频在 finish 时整段重识别一次，
	// 让最终文本与离线结果对齐；更长的音频保留流式分段结果，避免停止后长时间等待。
	maxASRStreamRefineSeconds = 20
)

var (
	errASRStreamTooLong  = errors.New("asr stream too long")
	errASRStreamNotFound = errors.New("asr stream session not found")
	errASRStreamClosed   = errors.New("asr stream session closed")
)

type asrStreamSession struct {
	id      string
	b       *bridge
	mu      sync.Mutex
	stream  *vad.Stream
	pcm     []byte
	total   int // 已追加 PCM16 样本数
	parts   []string
	text    string
	touched atomic.Int64 // UnixNano
	closed  bool
}

func pcm16BytesToFloat32(pcm []byte) []float32 {
	out := make([]float32, len(pcm)/2)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(pcm[2*i:]))) / 32768
	}
	return out
}

// joinASRStreamTexts 与 stt/sensevoice 的分段拼接规则保持一致（中文直接拼，拉丁/韩文
// 等词间补空格）。流式段之间没有跨段模型上下文，这里只做保守文本拼接。
func joinASRStreamTexts(parts []string) string {
	var b strings.Builder
	var last rune
	hasLast := false
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		first, _ := utf8.DecodeRuneInString(p)
		if hasLast && streamNeedsSpace(last, first) {
			b.WriteByte(' ')
		}
		b.WriteString(p)
		r, _ := utf8.DecodeLastRuneInString(p)
		last = r
		hasLast = true
	}
	return b.String()
}

func streamNeedsSpace(prevLast, nextFirst rune) bool {
	if unicode.IsSpace(prevLast) || unicode.IsSpace(nextFirst) {
		return false
	}
	if streamIsSpacingScript(prevLast) && streamIsSpacingScript(nextFirst) {
		return true
	}
	switch prevLast {
	case '.', ',', '!', '?', ';', ':':
		return streamIsSpacingScript(nextFirst)
	}
	return false
}

func streamIsSpacingScript(r rune) bool {
	if !(unicode.IsLetter(r) || unicode.IsDigit(r)) {
		return false
	}
	return !streamIsNoSpaceScript(r)
}

func streamIsNoSpaceScript(r rune) bool {
	switch {
	case r >= 0x4E00 && r <= 0x9FFF:
		return true
	case r >= 0x3400 && r <= 0x4DBF:
		return true
	case r >= 0x20000 && r <= 0x2EBEF:
		return true
	case r >= 0xF900 && r <= 0xFAFF:
		return true
	case r >= 0x3040 && r <= 0x309F:
		return true
	case r >= 0x30A0 && r <= 0x30FF:
		return true
	case r >= 0x31F0 && r <= 0x31FF:
		return true
	}
	return false
}

func (b *bridge) cleanupASRStreamsLocked(now time.Time) {
	for id, s := range b.streams {
		if now.Sub(s.lastTouched()) > asrStreamIdleTTL {
			delete(b.streams, id)
		}
	}
}

func (b *bridge) createASRStreamSession() (*asrStreamSession, error) {
	b.streamMu.Lock()
	defer b.streamMu.Unlock()
	if b.streams == nil {
		b.streams = make(map[string]*asrStreamSession)
	}
	b.cleanupASRStreamsLocked(time.Now())
	if len(b.streams) >= maxASRStreamSessions {
		return nil, errors.New("too many asr stream sessions")
	}
	var raw [16]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return nil, err
	}
	cfg := b.asrStreamVAD
	if cfg.MaxSegmentSeconds == 0 {
		cfg = vad.DefaultConfig()
		cfg.MaxSegmentSeconds = 4
	}
	cfg.Disabled = false
	st, err := vad.NewStream(cfg)
	if err != nil {
		return nil, err
	}
	id := hex.EncodeToString(raw[:])
	sess := &asrStreamSession{id: id, b: b, stream: st}
	sess.touched.Store(time.Now().UnixNano())
	b.streams[id] = sess
	log.Printf("ASR stream session created: %s (vad_mode=%s)", id, st.Info().Mode)
	return sess, nil
}

func (b *bridge) getASRStreamSession(id string) *asrStreamSession {
	b.streamMu.Lock()
	defer b.streamMu.Unlock()
	if b.streams == nil {
		return nil
	}
	s := b.streams[id]
	if s == nil {
		return nil
	}
	if time.Since(s.lastTouched()) > asrStreamIdleTTL {
		delete(b.streams, id)
		return nil
	}
	return s
}

func (s *asrStreamSession) lastTouched() time.Time {
	return time.Unix(0, s.touched.Load())
}

func (s *asrStreamSession) markTouched() {
	s.touched.Store(time.Now().UnixNano())
}

func (b *bridge) deleteASRStreamSession(id string) {
	b.streamMu.Lock()
	delete(b.streams, id)
	b.streamMu.Unlock()
}

func (s *asrStreamSession) transcribeSegmentsLocked(ctx context.Context, segs []vad.Segment) error {
	for _, seg := range segs {
		if seg.Start < 0 || seg.End > s.total || seg.Start >= seg.End {
			return errors.New("vad returned invalid segment")
		}
		segPCM := s.pcm[seg.Start*2 : seg.End*2]
		text, err := s.b.transcribeContext(ctx, segPCM, audioFormat{Rate: 16000, Width: 2, Channels: 1})
		if err != nil {
			return err
		}
		if strings.TrimSpace(text) != "" {
			s.parts = append(s.parts, text)
			s.text = joinASRStreamTexts(s.parts)
		}
	}
	return nil
}

func (s *asrStreamSession) appendChunk(ctx context.Context, chunk []byte) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return "", errASRStreamClosed
	}
	if len(chunk) == 0 {
		return s.text, nil
	}
	if len(chunk)%2 != 0 {
		return "", errors.New("odd PCM byte length")
	}
	if len(s.pcm)+len(chunk) > maxASRStreamBytes {
		return "", errASRStreamTooLong
	}
	s.pcm = append(s.pcm, chunk...)
	samples := pcm16BytesToFloat32(chunk)
	s.total += len(samples)
	segs, err := s.stream.Process(samples)
	if err != nil {
		return "", err
	}
	if err := s.transcribeSegmentsLocked(ctx, segs); err != nil {
		return "", err
	}
	s.markTouched()
	return s.text, nil
}

// pcm16HasEnergy 判断整段 PCM16 是否有明显语音能量，用于 VAD 完全漏检时的 finish 兜底。
// 纯静音不触发兜底，避免 SenseVoice 把静音解码成短 token。
func pcm16HasEnergy(pcm []byte) bool {
	if len(pcm) < 2 {
		return false
	}
	var sum float64
	n := len(pcm) / 2
	for i := 0; i < n; i++ {
		v := float64(int16(binary.LittleEndian.Uint16(pcm[2*i:]))) / 32768
		sum += v * v
	}
	return math.Sqrt(sum/float64(n)) >= 0.001
}

func (s *asrStreamSession) finish(ctx context.Context) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return "", errASRStreamClosed
	}
	refine := s.total <= maxASRStreamRefineSeconds*16000 && pcm16HasEnergy(s.pcm)
	if refine {
		// 仍调用 Flush 关闭流状态；其分段结果由整段校正在最终文本上覆盖。
		if _, err := s.stream.Flush(); err != nil {
			return "", err
		}
		text, err := s.b.transcribeContext(ctx, s.pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
		if err != nil {
			if len(s.parts) == 0 {
				return "", err
			}
			log.Printf("ASR stream final refinement failed, keep streamed text: %v", err)
		} else if strings.TrimSpace(text) != "" {
			s.parts = []string{text}
			s.text = joinASRStreamTexts(s.parts)
		}
	} else {
		segs, err := s.stream.Flush()
		if err != nil {
			return "", err
		}
		if err := s.transcribeSegmentsLocked(ctx, segs); err != nil {
			return "", err
		}
		// VAD 漏检兜底：如果整个会话没有任何已出文本，但音频有能量，则停止时整段识别一次
		// （go 后端会复用 LongTranscriber 的分段/VAD；≤60s 内存可控）。纯静音不触发。
		if len(s.parts) == 0 && pcm16HasEnergy(s.pcm) {
			text, err := s.b.transcribeContext(ctx, s.pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
			if err != nil {
				return "", err
			}
			if strings.TrimSpace(text) != "" {
				s.parts = append(s.parts, text)
				s.text = joinASRStreamTexts(s.parts)
			}
		}
	}
	s.closed = true
	s.markTouched()
	return s.text, nil
}

func (b *bridge) handleASRStreamCreate(w http.ResponseWriter, r *http.Request) {
	if !methodAllowed(w, r, http.MethodPost) {
		return
	}
	sess, err := b.createASRStreamSession()
	if err != nil {
		if strings.Contains(err.Error(), "too many") {
			w.Header().Set("Retry-After", "1")
			writeAPIError(w, http.StatusTooManyRequests, "识别会话过多，请稍后重试")
			return
		}
		log.Printf("ASR stream create error: %v", err)
		writeAPIError(w, http.StatusInternalServerError, "无法创建识别会话")
		return
	}
	writeAPIJSON(w, http.StatusOK, map[string]any{"session_id": sess.id})
}

func (b *bridge) handleASRStreamOp(w http.ResponseWriter, r *http.Request) {
	tail := strings.TrimPrefix(r.URL.Path, "/api/asr/stream/")
	parts := strings.Split(tail, "/")
	if len(parts) < 1 || len(parts) > 2 || parts[0] == "" {
		writeAPIError(w, http.StatusNotFound, "未知的识别接口")
		return
	}
	id := parts[0]
	action := ""
	if len(parts) == 2 {
		action = parts[1]
	}
	switch action {
	case "chunk":
		if !methodAllowed(w, r, http.MethodPost) {
			return
		}
		b.handleASRStreamChunk(w, r, id)
	case "finish":
		if !methodAllowed(w, r, http.MethodPost) {
			return
		}
		b.handleASRStreamFinish(w, r, id)
	case "":
		if r.Method == http.MethodDelete {
			b.deleteASRStreamSession(id)
			writeAPIJSON(w, http.StatusOK, map[string]any{"cancelled": true})
			return
		}
		writeAPIError(w, http.StatusNotFound, "未知的识别接口")
	default:
		writeAPIError(w, http.StatusNotFound, "未知的识别接口")
	}
}

func (b *bridge) handleASRStreamChunk(w http.ResponseWriter, r *http.Request, id string) {
	sess := b.getASRStreamSession(id)
	if sess == nil {
		writeAPIError(w, http.StatusNotFound, "识别会话不存在或已过期")
		return
	}
	if !b.tryAcquireSlot(b.asrSem) {
		writeAPIBusy(w)
		return
	}
	defer b.releaseSlot(b.asrSem)
	r.Body = http.MaxBytesReader(w, r.Body, maxASRStreamChunkBytes)
	body, err := io.ReadAll(r.Body)
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "音频块过大")
			return
		}
		writeAPIError(w, http.StatusBadRequest, "无法读取音频块")
		return
	}
	if len(body) == 0 || len(body)%2 != 0 {
		writeAPIError(w, http.StatusBadRequest, "音频块为空或 PCM 长度非法")
		return
	}
	text, err := sess.appendChunk(r.Context(), body)
	if err != nil {
		switch {
		case errors.Is(err, errASRStreamTooLong):
			writeAPIError(w, http.StatusRequestEntityTooLarge, "录音最长 60 秒")
		case r.Context().Err() != nil:
			return
		case errors.Is(err, errASRStreamClosed):
			writeAPIError(w, http.StatusConflict, "识别会话已结束")
		default:
			log.Printf("ASR stream chunk error: %v", err)
			writeAPIError(w, http.StatusBadGateway, "语音识别服务暂时不可用")
		}
		return
	}
	writeAPIJSON(w, http.StatusOK, map[string]any{"text": text, "final": false})
}

func (b *bridge) handleASRStreamFinish(w http.ResponseWriter, r *http.Request, id string) {
	sess := b.getASRStreamSession(id)
	if sess == nil {
		writeAPIError(w, http.StatusNotFound, "识别会话不存在或已过期")
		return
	}
	if !b.tryAcquireSlot(b.asrSem) {
		writeAPIBusy(w)
		return
	}
	defer b.releaseSlot(b.asrSem)
	text, err := sess.finish(r.Context())
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		if errors.Is(err, errASRStreamClosed) {
			writeAPIError(w, http.StatusConflict, "识别会话已结束")
			return
		}
		log.Printf("ASR stream finish error: %v", err)
		writeAPIError(w, http.StatusBadGateway, "语音识别服务暂时不可用")
		return
	}
	b.deleteASRStreamSession(id)
	writeAPIJSON(w, http.StatusOK, map[string]any{"text": text, "final": true})
}
