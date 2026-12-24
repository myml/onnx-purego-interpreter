package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/cmd/voice-api/internal/voicewav"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

// ---------------------------------------------------------------------------
// 测试用 fake 后端
// ---------------------------------------------------------------------------

type fakeChunk struct {
	samples    []float32
	sampleRate int
	final      bool
}

type fakeTTS struct {
	mu         sync.Mutex
	enabled    bool
	loaded     bool
	statusErr  string
	samples    []float32
	sampleRate int
	synthErr   error
	chunks     []fakeChunk
	streamErr  error

	synthCalls  int
	streamCalls int
	gotText     string
	gotSpeed    float64
	gotSilence  float64
}

func (f *fakeTTS) Synthesize(text string, speed, silenceScale float64) ([]float32, int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.synthCalls++
	f.gotText, f.gotSpeed, f.gotSilence = text, speed, silenceScale
	if f.synthErr != nil {
		return nil, 0, f.synthErr
	}
	return f.samples, f.sampleRate, nil
}

func (f *fakeTTS) SynthesizeStream(text string, speed, silenceScale float64, emit func([]float32, int, bool) error) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.streamCalls++
	f.gotText, f.gotSpeed, f.gotSilence = text, speed, silenceScale
	for _, c := range f.chunks {
		if err := emit(append([]float32(nil), c.samples...), c.sampleRate, c.final); err != nil {
			return err
		}
	}
	return f.streamErr
}

func (f *fakeTTS) Status() backendStatus {
	f.mu.Lock()
	defer f.mu.Unlock()
	return backendStatus{Enabled: f.enabled, Loaded: f.loaded, Error: f.statusErr}
}

func (f *fakeTTS) Warm() error { return nil }

type fakeASR struct {
	mu        sync.Mutex
	enabled   bool
	loaded    bool
	statusErr string
	text      string
	err       error

	calls  int
	gotPCM []float32
}

func (f *fakeASR) Transcribe(pcm []float32) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	f.gotPCM = append([]float32(nil), pcm...)
	if f.err != nil {
		return "", f.err
	}
	return f.text, nil
}

func (f *fakeASR) Status() backendStatus {
	f.mu.Lock()
	defer f.mu.Unlock()
	return backendStatus{Enabled: f.enabled, Loaded: f.loaded, Error: f.statusErr}
}

func (f *fakeASR) Warm() error { return nil }

// newTestApp 组合 fake 后端并丢弃日志。
func newTestApp(tts ttsService, asr asrService) *app {
	return &app{tts: tts, asr: asr, logger: log.New(io.Discard, "", 0)}
}

// newTestServer 启动 httptest 服务器。
func newTestServer(t *testing.T, a *app) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(a.routes())
	t.Cleanup(srv.Close)
	return srv
}

// ---------------------------------------------------------------------------
// 断言辅助
// ---------------------------------------------------------------------------

type apiErrorBody struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    string `json:"code"`
	} `json:"error"`
}

func parseAPIError(t *testing.T, body []byte) apiErrorBody {
	t.Helper()
	var eb apiErrorBody
	if err := json.Unmarshal(body, &eb); err != nil {
		t.Fatalf("error response is not JSON: %v; body=%q", err, body)
	}
	return eb
}

// assertAPIError 检查 HTTP 状态码、JSON 错误体与 code/message。
func assertAPIError(t *testing.T, resp *http.Response, body []byte, wantStatus int, wantCode string, msgParts ...string) {
	t.Helper()
	if resp.StatusCode != wantStatus {
		t.Errorf("status = %d, want %d; body=%q", resp.StatusCode, wantStatus, body)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	eb := parseAPIError(t, body)
	if eb.Error.Code != wantCode {
		t.Errorf("error.code = %q, want %q; message=%q", eb.Error.Code, wantCode, eb.Error.Message)
	}
	if eb.Error.Message == "" {
		t.Errorf("error.message is empty")
	}
	if eb.Error.Type != "invalid_request_error" && eb.Error.Type != "server_error" {
		t.Errorf("error.type = %q, want invalid_request_error/server_error", eb.Error.Type)
	}
	for _, part := range msgParts {
		if !strings.Contains(eb.Error.Message, part) {
			t.Errorf("error.message = %q, want to contain %q", eb.Error.Message, part)
		}
	}
}

// checkWAV 检查 EncodeWAV16 输出的头部与 PCM 负载。
func checkWAV(t *testing.T, wav []byte, wantRate int, wantPCM []byte) {
	t.Helper()
	if len(wav) < 44 || string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" || string(wav[12:16]) != "fmt " || string(wav[36:40]) != "data" {
		t.Fatalf("not a standard WAV: len=%d head=%q", len(wav), wav[:min(len(wav), 44)])
	}
	if got := binary.LittleEndian.Uint32(wav[4:8]); int(got) != 36+len(wantPCM) {
		t.Errorf("RIFF size = %d, want %d", got, 36+len(wantPCM))
	}
	if got := binary.LittleEndian.Uint16(wav[20:22]); got != 1 {
		t.Errorf("format tag = %d, want 1", got)
	}
	if got := binary.LittleEndian.Uint16(wav[22:24]); got != 1 {
		t.Errorf("channels = %d, want 1", got)
	}
	if got := binary.LittleEndian.Uint32(wav[24:28]); int(got) != wantRate {
		t.Errorf("rate = %d, want %d", got, wantRate)
	}
	if got := binary.LittleEndian.Uint32(wav[28:32]); int(got) != wantRate*2 {
		t.Errorf("byteRate = %d, want %d", got, wantRate*2)
	}
	if got := binary.LittleEndian.Uint16(wav[32:34]); got != 2 {
		t.Errorf("blockAlign = %d, want 2", got)
	}
	if got := binary.LittleEndian.Uint16(wav[34:36]); got != 16 {
		t.Errorf("bits = %d, want 16", got)
	}
	if got := binary.LittleEndian.Uint32(wav[40:44]); int(got) != len(wantPCM) {
		t.Errorf("data size = %d, want %d", got, len(wantPCM))
	}
	if !bytes.Equal(wav[44:], wantPCM) {
		t.Errorf("PCM payload mismatch")
	}
}

// flushRecorder 记录 Flush 次数，用于验证流式端点每句 flush。
type flushRecorder struct {
	*httptest.ResponseRecorder
	flushes int
}

func (f *flushRecorder) Flush() {
	f.flushes++
	f.ResponseRecorder.Flush()
}

// postJSON 发送 JSON POST 并读完响应体。
func postJSON(t *testing.T, url, body string) (*http.Response, []byte) {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	data, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read response: %v", err)
	}
	return resp, data
}

// ---------------------------------------------------------------------------
// /v1/audio/speech（WAV）
// ---------------------------------------------------------------------------

func TestSpeechWAV(t *testing.T) {
	samples := []float32{0, 0.5, -0.5, 1, -1}
	tts := &fakeTTS{enabled: true, loaded: true, samples: samples, sampleRate: 44100}
	asr := &fakeASR{enabled: true, loaded: true, text: "unused"}
	srv := newTestServer(t, newTestApp(tts, asr))

	body := `{"model":"melotts","input":"你好。","voice":"zh_CN","response_format":"wav","speed":1.25,"silence_scale":0.5}`
	resp, data := postJSON(t, srv.URL+"/v1/audio/speech", body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%q", resp.StatusCode, data)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "audio/wav" {
		t.Errorf("Content-Type = %q, want audio/wav", ct)
	}
	if cl := resp.Header.Get("Content-Length"); cl != strconv.Itoa(len(data)) {
		t.Errorf("Content-Length = %q, want %d", cl, len(data))
	}
	checkWAV(t, data, 44100, voicewav.Float32ToPCM16LE(samples))

	tts.mu.Lock()
	defer tts.mu.Unlock()
	if tts.synthCalls != 1 {
		t.Errorf("Synthesize calls = %d, want 1", tts.synthCalls)
	}
	if tts.gotText != "你好。" || tts.gotSpeed != 1.25 || tts.gotSilence != 0.5 {
		t.Errorf("Synthesize args = (%q, %v, %v), want (%q, 1.25, 0.5)", tts.gotText, tts.gotSpeed, tts.gotSilence, "你好。")
	}
}

func TestSpeechDefaultsAndIgnoredFields(t *testing.T) {
	tts := &fakeTTS{enabled: true, loaded: true, samples: []float32{0.25}, sampleRate: 44100}
	srv := newTestServer(t, newTestApp(tts, &fakeASR{enabled: true, loaded: true}))

	// 不传 response_format/speed/silence_scale/model/voice：默认 wav、1.0、0.2；其余字段忽略。
	resp, data := postJSON(t, srv.URL+"/v1/audio/speech", `{"input":"hi"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%q", resp.StatusCode, data)
	}
	checkWAV(t, data, 44100, voicewav.Float32ToPCM16LE([]float32{0.25}))

	tts.mu.Lock()
	gotText, gotSpeed, gotSilence := tts.gotText, tts.gotSpeed, tts.gotSilence
	tts.mu.Unlock()
	if gotText != "hi" || gotSpeed != defaultTTSSpeed || gotSilence != defaultTTSSilenceScale {
		t.Errorf("args = (%q, %v, %v), want (%q, %v, %v)", gotText, gotSpeed, gotSilence, "hi", defaultTTSSpeed, defaultTTSSilenceScale)
	}

	// 任意 model/voice 均被接受并忽略。
	resp, data = postJSON(t, srv.URL+"/v1/audio/speech", `{"model":"whatever","voice":"whatever2","input":"x","response_format":"WAV","speed":1,"silence_scale":1}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ignored fields: status = %d, want 200; body=%q", resp.StatusCode, data)
	}
}

func TestSpeechErrors(t *testing.T) {
	type tc struct {
		name       string
		body       string
		setup      func(*fakeTTS)
		wantStatus int
		wantCode   string
		msgParts   []string
		wantSynthN int
	}
	unavailable := fmt.Errorf("%w: load MeloTTS model from \"/x\": boom", errBackendUnavailable)
	cases := []tc{
		{name: "empty input", body: `{"input":""}`, wantStatus: 400, wantCode: "empty_input", msgParts: []string{"input"}},
		{name: "whitespace input", body: `{"input":"  \t "}`, wantStatus: 400, wantCode: "empty_input"},
		{name: "missing input", body: `{"model":"melotts"}`, wantStatus: 400, wantCode: "empty_input"},
		{name: "speed zero", body: `{"input":"x","speed":0}`, wantStatus: 400, wantCode: "invalid_speed"},
		{name: "speed negative", body: `{"input":"x","speed":-1}`, wantStatus: 400, wantCode: "invalid_speed"},
		{name: "speed wrong type", body: `{"input":"x","speed":"fast"}`, wantStatus: 400, wantCode: "invalid_json"},
		{name: "malformed json", body: `{`, wantStatus: 400, wantCode: "invalid_json"},
		{name: "empty body", body: ``, wantStatus: 400, wantCode: "invalid_json", msgParts: []string{"empty"}},
		{name: "trailing json", body: `{"input":"x"}{"input":"y"}`, wantStatus: 400, wantCode: "invalid_json"},
		{name: "unsupported format mp3", body: `{"input":"x","response_format":"mp3"}`, wantStatus: 400, wantCode: "unsupported_response_format", msgParts: []string{"/v1/audio/speech/stream"}},
		{name: "pcm on wav endpoint", body: `{"input":"x","response_format":"pcm"}`, wantStatus: 400, wantCode: "unsupported_response_format", msgParts: []string{"/stream"}},
		{name: "melotts no text", body: `{"input":"???"}`, setup: func(f *fakeTTS) { f.synthErr = melotts.ErrNoText }, wantStatus: 400, wantCode: "no_synthesizable_text", wantSynthN: 1},
		{name: "melotts invalid speed", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.synthErr = melotts.ErrInvalidSpeed }, wantStatus: 400, wantCode: "invalid_speed", wantSynthN: 1},
		{name: "backend unavailable", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.synthErr = unavailable }, wantStatus: 503, wantCode: "tts_unavailable", msgParts: []string{"load MeloTTS"}, wantSynthN: 1},
		{name: "disabled", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.enabled = false }, wantStatus: 503, wantCode: "tts_disabled", msgParts: []string{"-enable-tts"}},
		{name: "generic error", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.synthErr = errors.New("boom") }, wantStatus: 500, wantCode: "tts_failed", msgParts: []string{"boom"}, wantSynthN: 1},
		{name: "empty samples", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.samples = nil; f.sampleRate = 44100 }, wantStatus: 500, wantCode: "empty_audio", wantSynthN: 1},
		{name: "invalid sample rate", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.samples = []float32{0.1}; f.sampleRate = 0 }, wantStatus: 500, wantCode: "invalid_sample_rate", wantSynthN: 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tts := &fakeTTS{enabled: true, loaded: true, samples: []float32{0.25}, sampleRate: 44100}
			if c.setup != nil {
				c.setup(tts)
			}
			srv := newTestServer(t, newTestApp(tts, &fakeASR{enabled: true, loaded: true}))
			resp, data := postJSON(t, srv.URL+"/v1/audio/speech", c.body)
			assertAPIError(t, resp, data, c.wantStatus, c.wantCode, c.msgParts...)
			tts.mu.Lock()
			calls := tts.synthCalls
			tts.mu.Unlock()
			if calls != c.wantSynthN {
				t.Errorf("Synthesize calls = %d, want %d", calls, c.wantSynthN)
			}
		})
	}
}

func TestSpeechMethodNotAllowed(t *testing.T) {
	srv := newTestServer(t, newTestApp(&fakeTTS{enabled: true, loaded: true}, &fakeASR{enabled: true, loaded: true}))
	resp, err := http.Get(srv.URL + "/v1/audio/speech")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	assertAPIError(t, resp, data, http.StatusMethodNotAllowed, "method_not_allowed", "POST")
	if allow := resp.Header.Get("Allow"); allow != "POST" {
		t.Errorf("Allow = %q, want POST", allow)
	}
}

// ---------------------------------------------------------------------------
// /v1/audio/speech/stream（s16le PCM + X-Audio-* 头）
// ---------------------------------------------------------------------------

func TestSpeechStreamSuccess(t *testing.T) {
	chunks := []fakeChunk{
		{samples: []float32{0.25, -0.25}, sampleRate: 44100, final: false},
		{samples: []float32{0.5}, sampleRate: 44100, final: true},
	}
	tts := &fakeTTS{enabled: true, loaded: true, chunks: chunks}
	a := newTestApp(tts, &fakeASR{enabled: true, loaded: true})

	body := `{"model":"melotts","input":"第一句。第二句。","voice":"zh_CN","response_format":"pcm","speed":1.1,"silence_scale":0.3}`
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech/stream", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	fr := &flushRecorder{ResponseRecorder: rr}
	a.handleSpeechStream(fr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%q", rr.Code, rr.Body.String())
	}
	h := rr.Header()
	wantHeaders := map[string]string{
		"Content-Type":        "application/octet-stream",
		"X-Audio-Sample-Rate": "44100",
		"X-Audio-Width":       "2",
		"X-Audio-Channels":    "1",
		"X-Accel-Buffering":   "no",
	}
	for k, want := range wantHeaders {
		if got := h.Get(k); got != want {
			t.Errorf("header %s = %q, want %q", k, got, want)
		}
	}
	if cl := h.Get("Content-Length"); cl != "" {
		t.Errorf("Content-Length = %q, want empty (chunked stream)", cl)
	}
	wantBody := append(voicewav.Float32ToPCM16LE(chunks[0].samples), voicewav.Float32ToPCM16LE(chunks[1].samples)...)
	if !bytes.Equal(rr.Body.Bytes(), wantBody) {
		t.Errorf("body = %x, want %x", rr.Body.Bytes(), wantBody)
	}
	if bytes.HasPrefix(rr.Body.Bytes(), []byte("RIFF")) {
		t.Errorf("stream body must not contain a WAV header")
	}
	// 每句一次 flush + 结束时再次 flush。
	if fr.flushes != len(chunks)+1 {
		t.Errorf("Flush count = %d, want %d", fr.flushes, len(chunks)+1)
	}

	tts.mu.Lock()
	defer tts.mu.Unlock()
	if tts.streamCalls != 1 || tts.synthCalls != 0 {
		t.Errorf("calls: stream=%d synth=%d, want 1/0", tts.streamCalls, tts.synthCalls)
	}
	if tts.gotText != "第一句。第二句。" || tts.gotSpeed != 1.1 || tts.gotSilence != 0.3 {
		t.Errorf("args = (%q, %v, %v)", tts.gotText, tts.gotSpeed, tts.gotSilence)
	}
}

func TestSpeechStreamDefaults(t *testing.T) {
	tts := &fakeTTS{enabled: true, loaded: true, chunks: []fakeChunk{{samples: []float32{0.25}, sampleRate: 44100, final: true}}}
	a := newTestApp(tts, &fakeASR{enabled: true, loaded: true})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech/stream", strings.NewReader(`{"input":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	a.handleSpeechStream(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%q", rr.Code, rr.Body.String())
	}
	if got := rr.Header().Get("X-Audio-Sample-Rate"); got != "44100" {
		t.Errorf("X-Audio-Sample-Rate = %q", got)
	}
	tts.mu.Lock()
	defer tts.mu.Unlock()
	if tts.gotSpeed != defaultTTSSpeed || tts.gotSilence != defaultTTSSilenceScale {
		t.Errorf("defaults = (%v, %v), want (%v, %v)", tts.gotSpeed, tts.gotSilence, defaultTTSSpeed, defaultTTSSilenceScale)
	}
}

func TestSpeechStreamErrorsBeforeFirstChunk(t *testing.T) {
	unavailable := fmt.Errorf("%w: load MeloTTS model from \"/x\": boom", errBackendUnavailable)
	cases := []struct {
		name       string
		body       string
		setup      func(*fakeTTS)
		wantStatus int
		wantCode   string
		msgParts   []string
	}{
		{name: "empty input", body: `{"input":"  "}`, wantStatus: 400, wantCode: "empty_input"},
		{name: "unsupported format wav", body: `{"input":"x","response_format":"wav"}`, wantStatus: 400, wantCode: "unsupported_response_format", msgParts: []string{"/v1/audio/speech"}},
		{name: "no text", body: `{"input":"???"}`, setup: func(f *fakeTTS) { f.streamErr = melotts.ErrNoText }, wantStatus: 400, wantCode: "no_synthesizable_text"},
		{name: "load error", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.streamErr = unavailable }, wantStatus: 503, wantCode: "tts_unavailable", msgParts: []string{"load MeloTTS"}},
		{name: "disabled", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.enabled = false }, wantStatus: 503, wantCode: "tts_disabled"},
		{name: "generic error", body: `{"input":"x"}`, setup: func(f *fakeTTS) { f.streamErr = errors.New("boom") }, wantStatus: 500, wantCode: "tts_failed", msgParts: []string{"boom"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tts := &fakeTTS{enabled: true, loaded: true}
			if c.setup != nil {
				c.setup(tts)
			}
			a := newTestApp(tts, &fakeASR{enabled: true, loaded: true})
			req := httptest.NewRequest(http.MethodPost, "/v1/audio/speech/stream", strings.NewReader(c.body))
			req.Header.Set("Content-Type", "application/json")
			rr := httptest.NewRecorder()
			a.handleSpeechStream(rr, req)
			if rr.Code != c.wantStatus {
				t.Fatalf("status = %d, want %d; body=%q", rr.Code, c.wantStatus, rr.Body.String())
			}
			if ct := rr.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
				t.Errorf("Content-Type = %q, want JSON (error before stream started)", ct)
			}
			if got := rr.Header().Get("X-Audio-Sample-Rate"); got != "" {
				t.Errorf("X-Audio-Sample-Rate = %q, want empty before audio starts", got)
			}
			eb := parseAPIError(t, rr.Body.Bytes())
			if eb.Error.Code != c.wantCode {
				t.Errorf("error.code = %q, want %q (msg=%q)", eb.Error.Code, c.wantCode, eb.Error.Message)
			}
			for _, part := range c.msgParts {
				if !strings.Contains(eb.Error.Message, part) {
					t.Errorf("error.message = %q, want to contain %q", eb.Error.Message, part)
				}
			}
		})
	}
}

// TestSpeechStreamMidStreamError 验证已开始写音频后出错会中止连接（不会伪装成干净的 200 完成）。
// 使用真实 httptest 服务器以触发 net/http 对 panic(http.ErrAbortHandler) 的处理。
func TestSpeechStreamMidStreamError(t *testing.T) {
	tts := &fakeTTS{
		enabled: true, loaded: true,
		chunks:    []fakeChunk{{samples: []float32{0.25, 0.25}, sampleRate: 44100, final: false}},
		streamErr: errors.New("mid-stream boom"),
	}
	srv := newTestServer(t, newTestApp(tts, &fakeASR{enabled: true, loaded: true}))
	resp, err := http.Post(srv.URL+"/v1/audio/speech/stream", "application/json", strings.NewReader(`{"input":"x"}`))
	if err != nil {
		// 连接在响应头前/后被重置都说明不是干净完成；可接受。
		t.Logf("client observed aborted connection: %v", err)
		return
	}
	defer resp.Body.Close()
	data, readErr := io.ReadAll(resp.Body)
	if readErr == nil {
		t.Fatalf("expected aborted connection (read error), got clean EOF with %d bytes:\n%x", len(data), data)
	}
	t.Logf("client read aborted stream: got %d bytes then error: %v", len(data), readErr)
	// 首句已写出的 2 个样本（4 字节）应出现在客户端看到的数据中（若传输层已送达）。
	if len(data) > 4 {
		t.Errorf("unexpected extra bytes after first chunk: %d", len(data))
	}
	tts.mu.Lock()
	defer tts.mu.Unlock()
	if tts.streamCalls != 1 {
		t.Errorf("stream calls = %d, want 1", tts.streamCalls)
	}
}

// ---------------------------------------------------------------------------
// /v1/audio/transcriptions（multipart WAV -> JSON text）
// ---------------------------------------------------------------------------

// makeMultipartASR 构造 ASR multipart 请求体。includeFile=false 时不带 file 字段（测试缺失 file）。
func makeMultipartASR(t *testing.T, wav []byte, includeFile bool, fields map[string]string) (contentType string, body []byte) {
	t.Helper()
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for k, v := range fields {
		if err := w.WriteField(k, v); err != nil {
			t.Fatalf("WriteField: %v", err)
		}
	}
	if includeFile {
		part, err := w.CreateFormFile("file", "audio.wav")
		if err != nil {
			t.Fatalf("CreateFormFile: %v", err)
		}
		if _, err := part.Write(wav); err != nil {
			t.Fatalf("write file: %v", err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatalf("close multipart: %v", err)
	}
	return w.FormDataContentType(), buf.Bytes()
}

// postASR 发送 multipart ASR 请求。
func postASR(t *testing.T, srvURL string, wav []byte, includeFile bool, fields map[string]string) (*http.Response, []byte) {
	t.Helper()
	ct, body := makeMultipartASR(t, wav, includeFile, fields)
	resp, err := http.Post(srvURL+"/v1/audio/transcriptions", ct, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST ASR: %v", err)
	}
	data, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read ASR response: %v", err)
	}
	return resp, data
}

// makeTestWAV 构造 16k 单声道 16-bit WAV（samples 为已量化 PCM 字节）。
func makeTestWAV(t *testing.T, rate int, samples []float32) []byte {
	t.Helper()
	wav, err := voicewav.EncodeWAV16(samples, rate)
	if err != nil {
		t.Fatalf("EncodeWAV16: %v", err)
	}
	return wav
}

func TestTranscriptionsSuccess(t *testing.T) {
	asr := &fakeASR{enabled: true, loaded: true, text: "开饭时间"}
	srv := newTestServer(t, newTestApp(&fakeTTS{enabled: true, loaded: true}, asr))

	samples := make([]float32, 800) // 50 ms @ 16 kHz
	for i := range samples {
		samples[i] = float32((i%40)-20) / 40.0
	}
	wav := makeTestWAV(t, 16000, samples)
	resp, data := postASR(t, srv.URL, wav, true, map[string]string{"model": "sensevoice"})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%q", resp.StatusCode, data)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	var out struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatalf("response is not JSON: %v; body=%q", err, data)
	}
	if out.Text != "开饭时间" {
		t.Errorf("text = %q, want %q", out.Text, "开饭时间")
	}

	asr.mu.Lock()
	defer asr.mu.Unlock()
	if asr.calls != 1 {
		t.Errorf("Transcribe calls = %d, want 1", asr.calls)
	}
	wantPCM, err := voicewav.DecodeWAV16kMono(wav)
	if err != nil {
		t.Fatal(err)
	}
	if len(asr.gotPCM) != len(wantPCM) || len(asr.gotPCM) != 800 {
		t.Fatalf("gotPCM len = %d, want %d", len(asr.gotPCM), len(wantPCM))
	}
	for i := range wantPCM {
		if asr.gotPCM[i] != wantPCM[i] {
			t.Fatalf("gotPCM[%d] = %v, want %v", i, asr.gotPCM[i], wantPCM[i])
		}
	}
}

func TestTranscriptionsErrors(t *testing.T) {
	tooShort := makeTestWAV(t, 16000, make([]float32, 100)) // 6.25 ms < 25 ms
	valid := makeTestWAV(t, 16000, make([]float32, 800))
	unavailable := fmt.Errorf("%w: load SenseVoice model from \"/x\": boom", errBackendUnavailable)

	cases := []struct {
		name       string
		build      func(t *testing.T, srvURL string) (*http.Response, []byte)
		setup      func(*fakeASR)
		wantStatus int
		wantCode   string
		msgParts   []string
		wantCalls  int
	}{
		{
			name: "wrong sample rate",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				wav := makeTestWAV(t, 44100, make([]float32, 800))
				return postASR(t, u, wav, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "invalid_wav", msgParts: []string{"44100 Hz", "16000"},
		},
		{
			name: "stereo",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				// 手工构造 16k stereo 16-bit WAV（EncodeWAV16 只产 mono）。
				pcm := make([]byte, 16)
				wav := buildRawWAV(1, 2, 16000, 16, pcm)
				return postASR(t, u, wav, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "invalid_wav", msgParts: []string{"2 channels", "mono"},
		},
		{
			name: "8-bit",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				wav := buildRawWAV(1, 1, 16000, 8, make([]byte, 8))
				return postASR(t, u, wav, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "invalid_wav", msgParts: []string{"8-bit"},
		},
		{
			name: "float format tag",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				wav := buildRawWAV(3, 1, 16000, 16, make([]byte, 8))
				return postASR(t, u, wav, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "invalid_wav", msgParts: []string{"format tag 3"},
		},
		{
			name: "not a wav",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, []byte("this is not a wav file"), true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "invalid_wav", msgParts: []string{"RIFF/WAVE"},
		},
		{
			name: "empty file",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, nil, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "empty_file",
		},
		{
			name: "zero samples",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				wav := makeTestWAV(t, 16000, nil)
				return postASR(t, u, wav, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "empty_audio",
		},
		{
			name: "too short",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, tooShort, true, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "audio_too_short", msgParts: []string{"400"},
		},
		{
			name: "missing file field",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, nil, false, map[string]string{"model": "sensevoice"})
			},
			wantStatus: 400, wantCode: "missing_file", msgParts: []string{"file"},
		},
		{
			name: "not multipart",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				resp, err := http.Post(u+"/v1/audio/transcriptions", "application/json", strings.NewReader(`{}`))
				if err != nil {
					t.Fatal(err)
				}
				data, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				return resp, data
			},
			wantStatus: 400, wantCode: "invalid_multipart",
		},
		{
			name: "disabled",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.enabled = false },
			wantStatus: 503, wantCode: "asr_disabled", msgParts: []string{"-enable-asr"},
		},
		{
			name: "backend unavailable",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.err = unavailable },
			wantStatus: 503, wantCode: "asr_unavailable", msgParts: []string{"load SenseVoice"}, wantCalls: 1,
		},
		{
			name: "backend too short",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.err = sensevoice.ErrAudioTooShort },
			wantStatus: 400, wantCode: "audio_too_short", wantCalls: 1,
		},
		{
			name: "backend invalid pcm",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.err = sensevoice.ErrInvalidPCM },
			wantStatus: 400, wantCode: "invalid_pcm", wantCalls: 1,
		},
		{
			name: "backend model not found",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.err = sensevoice.ErrModelNotFound },
			wantStatus: 503, wantCode: "asr_unavailable", wantCalls: 1,
		},
		{
			name: "backend generic error",
			build: func(t *testing.T, u string) (*http.Response, []byte) {
				return postASR(t, u, valid, true, map[string]string{"model": "sensevoice"})
			},
			setup:      func(f *fakeASR) { f.err = errors.New("boom") },
			wantStatus: 500, wantCode: "asr_failed", msgParts: []string{"boom"}, wantCalls: 1,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			asr := &fakeASR{enabled: true, loaded: true, text: "unused"}
			if c.setup != nil {
				c.setup(asr)
			}
			srv := newTestServer(t, newTestApp(&fakeTTS{enabled: true, loaded: true}, asr))
			resp, data := c.build(t, srv.URL)
			assertAPIError(t, resp, data, c.wantStatus, c.wantCode, c.msgParts...)
			asr.mu.Lock()
			calls := asr.calls
			asr.mu.Unlock()
			if calls != c.wantCalls {
				t.Errorf("Transcribe calls = %d, want %d", calls, c.wantCalls)
			}
		})
	}
}

// buildRawWAV 构造任意格式字段的 WAV，仅用于测试解析器拒绝非法格式。
func buildRawWAV(tag, channels uint16, rate uint32, bits uint16, pcm []byte) []byte {
	fmtChunk := make([]byte, 16)
	binary.LittleEndian.PutUint16(fmtChunk[0:2], tag)
	binary.LittleEndian.PutUint16(fmtChunk[2:4], channels)
	binary.LittleEndian.PutUint32(fmtChunk[4:8], rate)
	binary.LittleEndian.PutUint32(fmtChunk[8:12], rate*uint32(channels)*uint32(bits/8))
	binary.LittleEndian.PutUint16(fmtChunk[12:14], channels*uint16(bits/8))
	binary.LittleEndian.PutUint16(fmtChunk[14:16], bits)
	var body []byte
	appendChunk := func(id string, data []byte) {
		body = append(body, id...)
		tmp := make([]byte, 4)
		binary.LittleEndian.PutUint32(tmp, uint32(len(data)))
		body = append(body, tmp...)
		body = append(body, data...)
		if len(data)%2 == 1 {
			body = append(body, 0)
		}
	}
	appendChunk("fmt ", fmtChunk)
	appendChunk("data", pcm)
	out := make([]byte, 12)
	copy(out[0:4], "RIFF")
	copy(out[8:12], "WAVE")
	binary.LittleEndian.PutUint32(out[4:8], uint32(4+len(body)))
	return append(out, body...)
}

func TestTranscriptionsMethodNotAllowed(t *testing.T) {
	srv := newTestServer(t, newTestApp(&fakeTTS{enabled: true, loaded: true}, &fakeASR{enabled: true, loaded: true}))
	resp, err := http.Get(srv.URL + "/v1/audio/transcriptions")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	assertAPIError(t, resp, data, http.StatusMethodNotAllowed, "method_not_allowed", "POST")
	if allow := resp.Header.Get("Allow"); allow != "POST" {
		t.Errorf("Allow = %q, want POST", allow)
	}
}

// ---------------------------------------------------------------------------
// /health 与路由
// ---------------------------------------------------------------------------

func TestHealthAndRouting(t *testing.T) {
	tts := &fakeTTS{enabled: true, loaded: true}
	asr := &fakeASR{enabled: true, loaded: false}
	srv := newTestServer(t, newTestApp(tts, asr))

	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status = %d, want 200; body=%q", resp.StatusCode, data)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	var h struct {
		Status  string        `json:"status"`
		Service string        `json:"service"`
		TTS     backendStatus `json:"tts"`
		ASR     backendStatus `json:"asr"`
	}
	if err := json.Unmarshal(data, &h); err != nil {
		t.Fatalf("health JSON: %v; body=%q", err, data)
	}
	if h.Status != "ok" || h.Service != "voice-api" {
		t.Errorf("health = %+v, want status=ok service=voice-api", h)
	}
	if !h.TTS.Enabled || !h.TTS.Loaded {
		t.Errorf("tts status = %+v, want enabled+loaded", h.TTS)
	}
	if !h.ASR.Enabled || h.ASR.Loaded {
		t.Errorf("asr status = %+v, want enabled+not loaded", h.ASR)
	}

	// 后端加载报错 → status=degraded（HTTP 仍 200）。
	tts.statusErr = "load failed"
	resp, err = http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	data, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if err := json.Unmarshal(data, &h); err != nil {
		t.Fatal(err)
	}
	if h.Status != "degraded" {
		t.Errorf("degraded status = %q, want degraded", h.Status)
	}
	if !strings.Contains(h.TTS.Error, "load failed") {
		t.Errorf("tts.error = %q, want to contain load failed", h.TTS.Error)
	}

	// POST /health → 405 + Allow GET。
	resp, err = http.Post(srv.URL+"/health", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	data, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	assertAPIError(t, resp, data, http.StatusMethodNotAllowed, "method_not_allowed", "GET")
	if allow := resp.Header.Get("Allow"); allow != "GET" {
		t.Errorf("Allow = %q, want GET", allow)
	}

	// 未知路径与根路径 → JSON 404。
	for _, path := range []string{"/nope", "/"} {
		resp, err = http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		data, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		assertAPIError(t, resp, data, http.StatusNotFound, "not_found")
	}
}

// TestSpeechStreamBridgeReadPattern 模拟 wyoming-bridge 的读取方式：
//   - parsePCMFormat：从 X-Audio-Sample-Rate / X-Audio-Width / X-Audio-Channels 读格式；
//   - readFirstPCM：对响应体 io.ReadFull(reader, 4096)；
//   - readRestPCM：循环 io.ReadFull(reader, 4096)，把 EOF/UnexpectedEOF 视为正常结束。
//
// 证明本服务的原始 PCM 流可被 bridge 直接消费（无 WAV 头、无长度前缀、s16le）。
func TestSpeechStreamBridgeReadPattern(t *testing.T) {
	// bridge readFirstPCM 的 4096 字节首读语义：首个句子 >=4096 字节时首读立即返回；
	// 首句不足 4096 字节时跨句累积到 4096（或流结束）——两种都验证。
	cases := []struct {
		name   string
		first  int // 第一句样本数
		second int // 第二句样本数
	}{
		{"first sentence >= 4096 bytes", 3000, 1000},    // 6000B + 2000B
		{"short first sentence accumulates", 100, 2100}, // 200B + 4200B
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mk := func(n int, base float32) []float32 {
				s := make([]float32, n)
				for i := range s {
					s[i] = float32((i%7)-3) / 10.0
				}
				s[0] = base
				return s
			}
			c1, c2 := mk(tc.first, 0.25), mk(tc.second, -0.25)
			tts := &fakeTTS{enabled: true, loaded: true, chunks: []fakeChunk{
				{samples: c1, sampleRate: 44100, final: false},
				{samples: c2, sampleRate: 44100, final: true},
			}}
			srv := newTestServer(t, newTestApp(tts, &fakeASR{enabled: true, loaded: true}))
			resp, err := http.Post(srv.URL+"/v1/audio/speech/stream", "application/json",
				strings.NewReader(`{"input":"第一句。第二句。","response_format":"pcm"}`))
			if err != nil {
				t.Fatalf("POST: %v", err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				data, _ := io.ReadAll(resp.Body)
				t.Fatalf("status = %d, want 200; body=%q", resp.StatusCode, data)
			}
			// 模拟 bridge parsePCMFormat：只读三个 X-Audio-* 头（默认 44100/2/1）。
			rate, width, channels := 44100, 2, 1
			if v := resp.Header.Get("X-Audio-Sample-Rate"); v != "" && v != "44100" {
				t.Errorf("X-Audio-Sample-Rate = %q, want 44100", v)
			}
			if v := resp.Header.Get("X-Audio-Width"); v != "" && v != "2" {
				t.Errorf("X-Audio-Width = %q, want 2", v)
			}
			if v := resp.Header.Get("X-Audio-Channels"); v != "" && v != "1" {
				t.Errorf("X-Audio-Channels = %q, want 1", v)
			}
			if rate != 44100 || width != 2 || channels != 1 {
				t.Fatalf("unexpected format")
			}

			// 模拟 bridge readFirstPCM：io.ReadFull 4096。
			buf := make([]byte, 4096)
			n, err := io.ReadFull(resp.Body, buf)
			if n == 0 {
				t.Fatalf("first read returned no bytes: %v", err)
			}
			got := append([]byte(nil), buf[:n]...)
			if n != 4096 {
				// 仅当流总长 < 4096 时允许；这里总长 8000/4400 > 4096，因此应恰好 4096 且 err=nil。
				t.Fatalf("first read n = %d, err = %v; want n=4096, err=nil", n, err)
			}
			// 模拟 bridge readRestPCM：循环 4096；EOF/UnexpectedEOF 结束。
			for {
				n, err = io.ReadFull(resp.Body, buf)
				if n > 0 {
					got = append(got, buf[:n]...)
				}
				if err != nil {
					if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
						break
					}
					t.Fatalf("readRestPCM-like read: %v", err)
				}
			}
			want := append(voicewav.Float32ToPCM16LE(c1), voicewav.Float32ToPCM16LE(c2)...)
			if !bytes.Equal(got, want) {
				t.Errorf("bridge-read PCM mismatch: got %d bytes, want %d bytes", len(got), len(want))
			}
			if len(got)%width != 0 {
				t.Errorf("PCM length %d is not aligned to width %d", len(got), width)
			}
		})
	}
}
