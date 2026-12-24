// 本文件实现 voice-api 的 HTTP 路由与处理器（OpenAI 兼容接口 + /health）。
//
// 与 wyoming-bridge 的协议对齐（见 README 的"与 bridge 对齐"）：
//   - POST /v1/audio/speech          JSON -> audio/wav（bridge 的 synthesize / fallback 路径）
//   - POST /v1/audio/speech/stream   JSON -> 原始 s16le PCM 流 + X-Audio-* 头（bridge 的 openTTSStream）
//   - POST /v1/audio/transcriptions  multipart file+model -> {"text": "..."}（bridge 的 transcribe）
//   - GET  /health                   后端启用/加载状态
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"strconv"
	"strings"

	"github.com/Kazuhito00/onnx-purego-interpreter/cmd/voice-api/internal/voicewav"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

const (
	defaultTTSSpeed        = 1.0
	defaultTTSSilenceScale = 0.2
	// maxTTSBodyBytes 限制 /v1/audio/speech* 的 JSON 请求体（1 MiB，足够长文本）。
	maxTTSBodyBytes = 1 << 20
	// maxASRUploadBytes 限制 ASR multipart 总大小（64 MiB；16 kHz mono s16 约 35 分钟）。
	maxASRUploadBytes = 64 << 20
	// maxASRMultipartMemory 是 ParseMultipartForm 的内存阈值；超过的 part 会落到临时文件。
	maxASRMultipartMemory = 8 << 20
	// minASRSamples 是 SenseVoice 前端最少样本数（25 ms @ 16 kHz）。
	minASRSamples = 400
)

// app 持有后端与日志器；routes 返回挂好所有端点的 Mux。
type app struct {
	tts    ttsService
	asr    asrService
	logger *log.Logger
}

// newApp 按配置创建懒加载后端（不加载模型）。长音频分段配置在 ASR 首次加载时生效：
// VADModelPath 为空时按 sensevoiceDir 自动查找 Silero VAD；找不到则能量分段。
func newApp(cfg config) *app {
	vadCfg := vad.DefaultConfig()
	vadCfg.Disabled = !cfg.VADEnabled
	if cfg.VADMaxSeconds > 0 {
		vadCfg.MaxSegmentSeconds = cfg.VADMaxSeconds
	}
	vadModel := strings.TrimSpace(cfg.VADModelPath)
	if vadModel == "" && !vadCfg.Disabled {
		vadModel = vad.DiscoverModelPath(cfg.SenseVoiceDir)
	}
	vadCfg.VADModelPath = vadModel
	return &app{
		tts: newMelottsService(cfg.EnableTTS, cfg.MelottsDir, cfg.MelottsModelFile),
		asr: newSenseVoiceService(cfg.EnableASR, cfg.SenseVoiceDir, cfg.ASRModel, cfg.ASRLanguage, cfg.ASRITN, vadCfg),
	}
}

// Warm 立即加载所有已启用后端（供 -preload 使用）；任一失败即返回错误。
func (a *app) Warm() error {
	if a.tts != nil {
		if err := a.tts.Warm(); err != nil {
			return fmt.Errorf("TTS: %w", err)
		}
	}
	if a.asr != nil {
		if err := a.asr.Warm(); err != nil {
			return fmt.Errorf("ASR: %w", err)
		}
	}
	return nil
}

func (a *app) logf(format string, args ...any) {
	if a.logger != nil {
		a.logger.Printf(format, args...)
	} else {
		log.Printf(format, args...)
	}
}

func (a *app) ttsStatus() backendStatus {
	if a.tts == nil {
		return backendStatus{}
	}
	return a.tts.Status()
}

func (a *app) asrStatus() backendStatus {
	if a.asr == nil {
		return backendStatus{}
	}
	return a.asr.Status()
}

// routes 注册全部端点。使用显式路径处理以返回 JSON 错误（而非 mux 默认纯文本 405/404）。
func (a *app) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/audio/speech", a.handleSpeech)
	mux.HandleFunc("/v1/audio/speech/stream", a.handleSpeechStream)
	mux.HandleFunc("/v1/audio/transcriptions", a.handleTranscriptions)
	mux.HandleFunc("/health", a.handleHealth)
	mux.HandleFunc("/", a.handleNotFound)
	return mux
}

// speechRequest 是 /v1/audio/speech 与 /v1/audio/speech/stream 的 JSON 请求体。
// 与 bridge 发送的字段一致：model、input、voice、response_format、speed、silence_scale。
// model/voice 被接受但忽略（当前只有单说话人中文 MeloTTS 模型）。
type speechRequest struct {
	Model          string   `json:"model"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice"`
	ResponseFormat string   `json:"response_format"`
	Speed          *float64 `json:"speed"`
	SilenceScale   *float64 `json:"silence_scale"`
}

// apiErr 是处理器内部的"带状态码错误"，统一转换为 OpenAI 风格 JSON 错误。
type apiErr struct {
	status int
	code   string
	msg    string
}

func (e *apiErr) Error() string { return e.msg }

// badRequest 构造 400 错误。
func badRequest(code, format string, args ...any) *apiErr {
	return &apiErr{status: http.StatusBadRequest, code: code, msg: fmt.Sprintf(format, args...)}
}

func typeForStatus(status int) string {
	if status >= 500 {
		return "server_error"
	}
	return "invalid_request_error"
}

// writeJSON 写 JSON 响应（application/json）。
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// writeAPIError 写 OpenAI 风格错误体：{"error":{"message":...,"type":...,"code":...}}。
// bridge 对非 2xx 响应只读取响应体文本作为错误信息，因此 message 必须自解释。
func writeAPIError(w http.ResponseWriter, status int, typ, code, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    typ,
			"code":    code,
		},
	})
}

// writeFieldError 把 *apiErr 或后端错误转换为 HTTP 错误响应。
func methodNotAllowed(w http.ResponseWriter, allow string) {
	w.Header().Set("Allow", allow)
	writeAPIError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed; use "+allow)
}

// writeTTSError 将 TTS 相关错误映射为 HTTP 状态码与 JSON 错误体。
//
//	400：input 为空/无可用文本（ErrNoText）/speed 非法/response_format 不支持/JSON 错误
//	503：后端被禁用（tts_disabled）或模型加载失败（tts_unavailable）
//	500：其它合成/模型输出错误
func writeTTSError(w http.ResponseWriter, err error) {
	var ae *apiErr
	if errors.As(err, &ae) {
		writeAPIError(w, ae.status, typeForStatus(ae.status), ae.code, ae.msg)
		return
	}
	switch {
	case errors.Is(err, errBackendDisabled):
		writeAPIError(w, http.StatusServiceUnavailable, "server_error", "tts_disabled",
			"TTS backend is disabled on this server (start with -enable-tts=true and -melotts-dir)")
	case errors.Is(err, errBackendUnavailable):
		writeAPIError(w, http.StatusServiceUnavailable, "server_error", "tts_unavailable", err.Error())
	case errors.Is(err, melotts.ErrNoText):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "no_synthesizable_text",
			"input has no synthesizable text after text normalization: "+err.Error())
	case errors.Is(err, melotts.ErrInvalidSpeed):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_speed", err.Error())
	case errors.Is(err, melotts.ErrInvalidLengthScale):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_length_scale", err.Error())
	case errors.Is(err, melotts.ErrModelOutput):
		writeAPIError(w, http.StatusInternalServerError, "server_error", "tts_model_output", err.Error())
	default:
		writeAPIError(w, http.StatusInternalServerError, "server_error", "tts_failed", err.Error())
	}
}

// writeASRError 将 ASR 相关错误映射为 HTTP 状态码与 JSON 错误体。
//
//	400：音频为空/过短、非法 PCM、WAV 格式不符合（handler 在调用后端前已校验 WAV，这里兜底）
//	503：后端被禁用（asr_disabled）或模型加载失败/选择失败（asr_unavailable）
//	500：其它推理错误
func writeASRError(w http.ResponseWriter, err error) {
	var ae *apiErr
	if errors.As(err, &ae) {
		writeAPIError(w, ae.status, typeForStatus(ae.status), ae.code, ae.msg)
		return
	}
	switch {
	case errors.Is(err, errBackendDisabled):
		writeAPIError(w, http.StatusServiceUnavailable, "server_error", "asr_disabled",
			"ASR backend is disabled on this server (start with -enable-asr=true and -sensevoice-dir)")
	case errors.Is(err, errBackendUnavailable):
		writeAPIError(w, http.StatusServiceUnavailable, "server_error", "asr_unavailable", err.Error())
	case errors.Is(err, sensevoice.ErrEmptyAudio):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "empty_audio", "audio is empty")
	case errors.Is(err, sensevoice.ErrAudioTooShort):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "audio_too_short", err.Error())
	case errors.Is(err, sensevoice.ErrInvalidPCM):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_pcm", err.Error())
	case errors.Is(err, sensevoice.ErrInvalidLanguage):
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "invalid_language", err.Error())
	case errors.Is(err, sensevoice.ErrModelNotFound), errors.Is(err, sensevoice.ErrUnsupportedModel):
		writeAPIError(w, http.StatusServiceUnavailable, "server_error", "asr_unavailable", err.Error())
	default:
		writeAPIError(w, http.StatusInternalServerError, "server_error", "asr_failed", err.Error())
	}
}

// decodeSpeechRequest 解析并限制 JSON 请求体大小。
func decodeSpeechRequest(w http.ResponseWriter, r *http.Request) (speechRequest, error) {
	var req speechRequest
	r.Body = http.MaxBytesReader(w, r.Body, maxTTSBodyBytes)
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(&req); err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			return req, &apiErr{status: http.StatusRequestEntityTooLarge, code: "request_too_large",
				msg: fmt.Sprintf("request body too large (max %d bytes)", maxTTSBodyBytes)}
		}
		if errors.Is(err, io.EOF) {
			return req, badRequest("invalid_json", "request body is empty (expected a JSON object)")
		}
		return req, badRequest("invalid_json", "invalid JSON body: %v", err)
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		if err == nil {
			return req, badRequest("invalid_json", "request body must contain exactly one JSON object")
		}
		return req, badRequest("invalid_json", "invalid trailing data after JSON body: %v", err)
	}
	return req, nil
}

// resolveSpeechParams 校验 input/speed/silence_scale 并返回有效值（缺省 speed=1.0、silence_scale=0.2）。
// speed 必须为有限正数；silence_scale 必须为有限数（其生效区间 [0.01,10] 由 melotts 语义决定）。
func resolveSpeechParams(req *speechRequest) (speed, silenceScale float64, err error) {
	if strings.TrimSpace(req.Input) == "" {
		return 0, 0, badRequest("empty_input", "input is required and must not be empty")
	}
	speed = defaultTTSSpeed
	if req.Speed != nil {
		speed = *req.Speed
	}
	if math.IsNaN(speed) || math.IsInf(speed, 0) || speed <= 0 {
		return 0, 0, badRequest("invalid_speed", "speed must be a finite number > 0 (got %v)", speed)
	}
	silenceScale = defaultTTSSilenceScale
	if req.SilenceScale != nil {
		silenceScale = *req.SilenceScale
	}
	if math.IsNaN(silenceScale) || math.IsInf(silenceScale, 0) {
		return 0, 0, badRequest("invalid_silence_scale", "silence_scale must be a finite number (got %v)", silenceScale)
	}
	return speed, silenceScale, nil
}

// checkTTSResponseFormat 校验 response_format；空字符串按端点默认（wav / pcm）处理。
func checkTTSResponseFormat(req *speechRequest, want, endpoint, alternate string) error {
	got := strings.ToLower(strings.TrimSpace(req.ResponseFormat))
	if got == "" {
		got = want
	}
	if got != want {
		hint := ""
		if alternate != "" {
			hint = "; use " + alternate
		}
		return badRequest("unsupported_response_format",
			"response_format %q is not supported by %s (only %q%s)", req.ResponseFormat, endpoint, want, hint)
	}
	return nil
}

// handleSpeech 处理 POST /v1/audio/speech：整段合成并返回 WAV（audio/wav）。
func (a *app) handleSpeech(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w, http.MethodPost)
		return
	}
	if st := a.ttsStatus(); !st.Enabled {
		writeTTSError(w, errBackendDisabled)
		return
	}
	req, err := decodeSpeechRequest(w, r)
	if err != nil {
		writeTTSError(w, err)
		return
	}
	speed, silenceScale, err := resolveSpeechParams(&req)
	if err != nil {
		writeTTSError(w, err)
		return
	}
	if err := checkTTSResponseFormat(&req, "wav", "/v1/audio/speech", "POST /v1/audio/speech/stream for pcm"); err != nil {
		writeTTSError(w, err)
		return
	}

	samples, sampleRate, err := a.tts.Synthesize(req.Input, speed, silenceScale)
	if err != nil {
		writeTTSError(w, err)
		return
	}
	if sampleRate <= 0 {
		writeTTSError(w, &apiErr{status: http.StatusInternalServerError, code: "invalid_sample_rate",
			msg: fmt.Sprintf("TTS returned invalid sample rate %d", sampleRate)})
		return
	}
	if len(samples) == 0 {
		writeTTSError(w, &apiErr{status: http.StatusInternalServerError, code: "empty_audio",
			msg: "TTS produced no audio samples"})
		return
	}
	wav, err := voicewav.EncodeWAV16(samples, sampleRate)
	if err != nil {
		writeTTSError(w, &apiErr{status: http.StatusInternalServerError, code: "encode_failed", msg: err.Error()})
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	if _, err := w.Write(wav); err != nil {
		a.logf("write speech WAV response failed: %v", err)
	}
}

// handleSpeechStream 处理 POST /v1/audio/speech/stream：按句把 float32 样本转成 s16le PCM
// 直接写入响应体并 flush；响应头与 bridge 的 parsePCMFormat/readFirstPCM/readRestPCM 对齐：
//
//	Content-Type: application/octet-stream
//	X-Audio-Sample-Rate: 44100
//	X-Audio-Width: 2
//	X-Audio-Channels: 1
//	X-Accel-Buffering: no
//
// 响应体只有原始 PCM（无 WAV 头、无长度前缀），字节序 little-endian。
// 为避免在响应头已发出后无法返回 JSON 错误：首句回调到达前不写响应头；若合成/校验在首句前
// 失败，返回正常的 JSON 4xx/5xx。若在已开始写出音频后失败，只能记录日志并中止连接
// （panic(http.ErrAbortHandler)，客户端看到非正常结束）。
func (a *app) handleSpeechStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w, http.MethodPost)
		return
	}
	if st := a.ttsStatus(); !st.Enabled {
		writeTTSError(w, errBackendDisabled)
		return
	}
	req, err := decodeSpeechRequest(w, r)
	if err != nil {
		writeTTSError(w, err)
		return
	}
	speed, silenceScale, err := resolveSpeechParams(&req)
	if err != nil {
		writeTTSError(w, err)
		return
	}
	if err := checkTTSResponseFormat(&req, "pcm", "/v1/audio/speech/stream", "POST /v1/audio/speech for wav"); err != nil {
		writeTTSError(w, err)
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeTTSError(w, &apiErr{status: http.StatusInternalServerError, code: "streaming_unsupported",
			msg: "response writer does not support flushing"})
		return
	}

	started := false
	emit := func(samples []float32, sampleRate int, final bool) error {
		if sampleRate <= 0 {
			return fmt.Errorf("voice-api: TTS returned invalid sample rate %d", sampleRate)
		}
		if !started {
			started = true
			h := w.Header()
			h.Set("Content-Type", "application/octet-stream")
			h.Set("X-Audio-Sample-Rate", strconv.Itoa(sampleRate))
			h.Set("X-Audio-Width", "2")
			h.Set("X-Audio-Channels", "1")
			h.Set("X-Accel-Buffering", "no")
			h.Set("Cache-Control", "no-store")
			w.WriteHeader(http.StatusOK)
		}
		if len(samples) > 0 {
			if _, err := w.Write(voicewav.Float32ToPCM16LE(samples)); err != nil {
				return fmt.Errorf("voice-api: write PCM chunk: %w", err)
			}
		}
		flusher.Flush() // 每句立即 flush，bridge 的 readFirstPCM 才能尽早拿到音频
		return nil
	}

	if err := a.tts.SynthesizeStream(req.Input, speed, silenceScale, emit); err != nil {
		if !started {
			writeTTSError(w, err)
			return
		}
		a.logf("speech stream failed after audio started (input=%q): %v", truncate(req.Input, 120), err)
		panic(http.ErrAbortHandler)
	}
	if !started {
		writeTTSError(w, &apiErr{status: http.StatusInternalServerError, code: "empty_audio",
			msg: "TTS stream produced no audio chunks"})
		return
	}
	flusher.Flush()
}

// truncate 截断日志中的长文本（按 rune，避免切断 UTF-8）。
func truncate(s string, maxRunes int) string {
	r := []rune(s)
	if len(r) <= maxRunes {
		return s
	}
	return string(r[:maxRunes]) + "…"
}

// handleTranscriptions 处理 POST /v1/audio/transcriptions：
// multipart/form-data，字段 file（WAV，必须 16 kHz/单声道/16-bit PCM）与 model（接受但忽略）。
// 返回 JSON {"text": "..."}。默认 Language=auto、ITN=false 来自服务启动 flags。
func (a *app) handleTranscriptions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w, http.MethodPost)
		return
	}
	if st := a.asrStatus(); !st.Enabled {
		writeASRError(w, errBackendDisabled)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxASRUploadBytes)
	if err := r.ParseMultipartForm(maxASRMultipartMemory); err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			writeASRError(w, &apiErr{status: http.StatusRequestEntityTooLarge, code: "request_too_large",
				msg: fmt.Sprintf("multipart body too large (max %d MiB)", maxASRUploadBytes>>20)})
			return
		}
		writeASRError(w, badRequest("invalid_multipart", "invalid multipart/form-data request: %v", err))
		return
	}
	if r.MultipartForm != nil {
		defer func() { _ = r.MultipartForm.RemoveAll() }()
	}

	file, _, err := r.FormFile("file")
	if err != nil {
		msg := "multipart field \"file\" (WAV audio) is required"
		if !errors.Is(err, http.ErrMissingFile) {
			msg = "read multipart field \"file\": " + err.Error()
		}
		writeASRError(w, badRequest("missing_file", "%s", msg))
		return
	}
	defer file.Close()

	data, err := io.ReadAll(io.LimitReader(file, maxASRUploadBytes+1))
	if err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			writeASRError(w, &apiErr{status: http.StatusRequestEntityTooLarge, code: "request_too_large",
				msg: fmt.Sprintf("uploaded file too large (max %d MiB)", maxASRUploadBytes>>20)})
			return
		}
		writeASRError(w, badRequest("read_file", "read uploaded file: %v", err))
		return
	}
	if len(data) > maxASRUploadBytes {
		writeASRError(w, &apiErr{status: http.StatusRequestEntityTooLarge, code: "request_too_large",
			msg: fmt.Sprintf("uploaded file too large (max %d MiB)", maxASRUploadBytes>>20)})
		return
	}
	if len(data) == 0 {
		writeASRError(w, badRequest("empty_file", "uploaded file is empty"))
		return
	}

	pcm, err := voicewav.DecodeWAV16kMono(data)
	if err != nil {
		writeASRError(w, badRequest("invalid_wav", "file is not a supported WAV: %v", err))
		return
	}
	if len(pcm) == 0 {
		writeASRError(w, badRequest("empty_audio", "WAV contains no audio samples"))
		return
	}
	if len(pcm) < minASRSamples {
		writeASRError(w, badRequest("audio_too_short",
			"audio is too short: got %d samples, need at least %d (25 ms at 16 kHz)", len(pcm), minASRSamples))
		return
	}

	text, err := a.asr.Transcribe(pcm)
	if err != nil {
		writeASRError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"text": text})
}

// handleHealth 处理 GET /health：返回服务与两个后端的启用/加载状态。
// status 为 "ok"，或某个已启用后端加载报错时为 "degraded"（HTTP 仍为 200，便于 bridge/脚本探活）。
func (a *app) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w, http.MethodGet)
		return
	}
	ts := a.ttsStatus()
	as := a.asrStatus()
	status := "ok"
	if ts.Error != "" || as.Error != "" {
		status = "degraded"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":  status,
		"service": "voice-api",
		"tts":     ts,
		"asr":     as,
	})
}

// handleNotFound 对未知路径返回 JSON 404。
func (a *app) handleNotFound(w http.ResponseWriter, r *http.Request) {
	writeAPIError(w, http.StatusNotFound, "invalid_request_error", "not_found",
		"not found: "+r.Method+" "+r.URL.Path+" (endpoints: GET /health, POST /v1/audio/speech, POST /v1/audio/speech/stream, POST /v1/audio/transcriptions)")
}
