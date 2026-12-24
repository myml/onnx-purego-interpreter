package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func testSettings(t *testing.T) *settingsStore {
	t.Helper()
	store, err := newSettingsStore(filepath.Join(t.TempDir(), "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	return store
}

// TestHTTPBackendsUnchanged 用两个 httptest 假后端验证默认 http 模式仍然发送与
// 原 bridge 相同的请求，并正确解析 WAV/raw PCM/ASR JSON。不加载任何模型。
func TestHTTPBackendsUnchanged(t *testing.T) {
	const wantPCM = "\x01\x00\x02\x00\x03\x00\x04\x00"
	var ttsCalls, streamCalls, asrCalls int
	var ttsPayload map[string]any
	var asrModelField string

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		ttsCalls++
		if r.Method != http.MethodPost {
			t.Errorf("TTS method = %s", r.Method)
		}
		if err := json.NewDecoder(r.Body).Decode(&ttsPayload); err != nil {
			t.Errorf("TTS request JSON: %v", err)
		}
		wav, err := encodeWAV([]byte(wantPCM), audioFormat{Rate: 44100, Width: 2, Channels: 1})
		if err != nil {
			t.Errorf("encodeWAV: %v", err)
		}
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write(wav)
	})
	mux.HandleFunc("/v1/audio/speech/stream", func(w http.ResponseWriter, r *http.Request) {
		streamCalls++
		w.Header().Set("Content-Type", "audio/pcm")
		w.Header().Set("X-Audio-Sample-Rate", "44100")
		w.Header().Set("X-Audio-Width", "2")
		w.Header().Set("X-Audio-Channels", "1")
		_, _ = w.Write([]byte(wantPCM))
	})
	mux.HandleFunc("/v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		asrCalls++
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Errorf("ASR multipart: %v", err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		asrModelField = r.FormValue("model")
		file, _, err := r.FormFile("file")
		if err != nil {
			t.Errorf("ASR form file: %v", err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		defer file.Close()
		data, _ := io.ReadAll(file)
		wav, err := parseWAV(data)
		if err != nil {
			t.Errorf("ASR uploaded WAV: %v", err)
		} else if wav.Format.Rate != 16000 || wav.Format.Width != 2 || wav.Format.Channels != 1 {
			t.Errorf("ASR uploaded format = %+v", wav.Format)
		} else if string(wav.PCM) != wantPCM {
			t.Errorf("ASR uploaded PCM = %x", wav.PCM)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":"你好"}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	b := makeBridge(
		srv.URL+"/v1/audio/transcriptions", "sensevoice",
		srv.URL+"/v1/audio/speech", "melotts", "zh_CN",
		testSettings(t),
	)
	if b.asrBackend != "http" || b.ttsBackend != "http" || b.goState != nil {
		t.Fatalf("default backends = asr:%q tts:%q goState:%v", b.asrBackend, b.ttsBackend, b.goState)
	}

	// WAV 合成：默认 settings speed=1.0 / silence_scale=0.2。
	wav, err := b.synthesize("你好世界")
	if err != nil {
		t.Fatalf("synthesize: %v", err)
	}
	if wav.Format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) {
		t.Errorf("synthesize format = %+v", wav.Format)
	}
	if string(wav.PCM) != wantPCM {
		t.Errorf("synthesize PCM = %x, want %x", wav.PCM, wantPCM)
	}
	if ttsCalls != 1 || streamCalls != 0 || asrCalls != 0 {
		t.Errorf("calls after synthesize = tts:%d stream:%d asr:%d", ttsCalls, streamCalls, asrCalls)
	}
	if ttsPayload["model"] != "melotts" || ttsPayload["input"] != "你好世界" ||
		ttsPayload["voice"] != "zh_CN" || ttsPayload["response_format"] != "wav" ||
		ttsPayload["speed"] != 1.0 || ttsPayload["silence_scale"] != 0.2 {
		t.Errorf("TTS request payload = %#v", ttsPayload)
	}

	// 单次覆盖参数也按旧路径传给 HTTP 后端。
	if _, err := b.synthesizeWithOptions("覆盖", 1.5, 0.5); err != nil {
		t.Fatalf("synthesizeWithOptions: %v", err)
	}
	if ttsPayload["input"] != "覆盖" || ttsPayload["speed"] != 1.5 || ttsPayload["silence_scale"] != 0.5 {
		t.Errorf("TTS override payload = %#v", ttsPayload)
	}

	// 流式：从响应头解析格式并读取 raw PCM。
	stream, err := b.openTTSStream(context.Background(), "流式")
	if err != nil {
		t.Fatalf("openTTSStream: %v", err)
	}
	streamPCM, err := io.ReadAll(stream.body)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close stream: %v", err)
	}
	if stream.format != (audioFormat{Rate: 44100, Width: 2, Channels: 1}) {
		t.Errorf("stream format = %+v", stream.format)
	}
	if string(streamPCM) != wantPCM {
		t.Errorf("stream PCM = %x, want %x", streamPCM, wantPCM)
	}
	if streamCalls != 1 {
		t.Errorf("streamCalls = %d, want 1", streamCalls)
	}

	// ASR：仍是 multipart WAV + model 字段 + JSON text。
	text, err := b.transcribe([]byte(wantPCM), audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		t.Fatalf("transcribe: %v", err)
	}
	if text != "你好" {
		t.Errorf("transcribe = %q, want 你好", text)
	}
	if asrModelField != "sensevoice" {
		t.Errorf("ASR model field = %q, want sensevoice", asrModelField)
	}
	if asrCalls != 1 {
		t.Errorf("asrCalls = %d, want 1", asrCalls)
	}
}

// TestHTTPBackendErrorsPreserved 验证旧 HTTP 路径的状态码/响应错误处理仍生效。
func TestHTTPBackendErrorsPreserved(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "backend unavailable", http.StatusServiceUnavailable)
	}))
	defer srv.Close()
	b := makeBridge(srv.URL+"/asr", "sensevoice", srv.URL+"/tts", "melotts", "zh_CN", testSettings(t))
	if _, err := b.transcribe([]byte{0, 0}, audioFormat{Rate: 16000, Width: 2, Channels: 1}); err == nil || !strings.Contains(err.Error(), "ASR backend HTTP 503") {
		t.Errorf("transcribe error = %v", err)
	}
	if _, err := b.synthesize("x"); err == nil || !strings.Contains(err.Error(), "TTS backend HTTP 503") {
		t.Errorf("synthesize error = %v", err)
	}
	if _, err := b.openTTSStream(context.Background(), "x"); err == nil || !strings.Contains(err.Error(), "TTS stream backend HTTP 503") {
		t.Errorf("stream error = %v", err)
	}
}

func TestBackendSelectionHelpers(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want string
		ok   bool
	}{
		{"", "http", true}, {"http", "http", true}, {"HTTP", "http", true},
		{"go", "go", true}, {" Go ", "go", true}, {"grpc", "", false},
	} {
		got, err := normalizeBackend(tc.in)
		if (err == nil) != tc.ok || got != tc.want {
			t.Errorf("normalizeBackend(%q) = %q, %v; want %q, ok=%v", tc.in, got, err, tc.want, tc.ok)
		}
	}
	for _, tc := range []struct {
		in   string
		want string
		ok   bool
	}{
		{"", "auto", true}, {"sensevoice", "auto", true}, {"auto", "auto", true},
		{"fp32", "fp32", true}, {"INT8", "int8", true}, {"model.onnx", "", false},
	} {
		got, err := goASRModelSelection(tc.in)
		if (err == nil) != tc.ok || got != tc.want {
			t.Errorf("goASRModelSelection(%q) = %q, %v; want %q, ok=%v", tc.in, got, err, tc.want, tc.ok)
		}
	}

	// 默认 HTTP 后端不得加载任何模型；非法后端应报错；go 后端缺少目录应报错。
	b := makeBridge("http://127.0.0.1:1/a", "sensevoice", "http://127.0.0.1:1/t", "melotts", "zh_CN", testSettings(t))
	if err := configureGoBackends(b, "http", "http", "", "", ""); err != nil {
		t.Errorf("configureGoBackends(http,http): %v", err)
	}
	if b.goState != nil {
		t.Errorf("http/http loaded go state: %+v", b.goState)
	}
	if err := configureGoBackends(b, "bogus", "http", "", "", ""); err == nil {
		t.Error("configureGoBackends(bogus) = nil, want error")
	}
	if err := configureGoBackends(b, "http", "go", "", "", "auto"); err == nil {
		t.Error("configureGoBackends(go ASR without dir) = nil, want error")
	}
}

func TestFloat32ToPCM16(t *testing.T) {
	in := []float32{0, 1, -1, 0.5, -0.5, 1.5, -1.5, float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))}
	// 与 Python (clip(-1,1)*32767).astype("<i2") 对齐：乘后向零截断，不做四舍五入。
	want := []int16{0, 32767, -32767, 16383, -16383, 32767, -32767, 0, 32767, -32767}
	got := float32ToPCM16(in)
	if len(got) != len(want)*2 {
		t.Fatalf("pcm len = %d, want %d", len(got), len(want)*2)
	}
	for i, w := range want {
		if v := int16(binary.LittleEndian.Uint16(got[2*i:])); v != w {
			t.Errorf("sample %d = %d, want %d", i, v, w)
		}
	}
}

func TestDecodeUploadedWAV16kMono(t *testing.T) {
	pcm := []byte{1, 0, 2, 0, 3, 0}
	okWAV, err := encodeWAV(pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := decodeUploadedWAV16kMono(okWAV); !ok || !reflect.DeepEqual(got, pcm) {
		t.Errorf("16k mono WAV decode = %x, %v; want %x, true", got, ok, pcm)
	}
	for _, f := range []audioFormat{
		{Rate: 44100, Width: 2, Channels: 1},
		{Rate: 16000, Width: 2, Channels: 2},
		{Rate: 16000, Width: 1, Channels: 1},
	} {
		wav, err := encodeWAV(pcm, f)
		if err != nil {
			continue // encodeWAV 只支持 16-bit；1-byte 样本无法构造，跳过
		}
		if _, ok := decodeUploadedWAV16kMono(wav); ok {
			t.Errorf("format %+v unexpectedly accepted", f)
		}
	}
	if _, ok := decodeUploadedWAV16kMono([]byte("not a wav")); ok {
		t.Error("garbage WAV accepted")
	}
}

func TestUITTSEndpointsWithHTTPBackend(t *testing.T) {
	const wantPCM = "\x05\x00\x06\x00"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/audio/speech":
			wav, _ := encodeWAV([]byte(wantPCM), audioFormat{Rate: 44100, Width: 2, Channels: 1})
			_, _ = w.Write(wav)
		case "/v1/audio/speech/stream":
			w.Header().Set("X-Audio-Sample-Rate", "44100")
			w.Header().Set("X-Audio-Width", "2")
			w.Header().Set("X-Audio-Channels", "1")
			_, _ = w.Write([]byte(wantPCM))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	b := makeBridge(srv.URL+"/asr", "sensevoice", srv.URL+"/v1/audio/speech", "melotts", "zh_CN", testSettings(t))

	req := httptest.NewRequest(http.MethodPost, "/api/tts", strings.NewReader(`{"text":"你好"}`))
	rec := httptest.NewRecorder()
	b.handleUITTS(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("/api/tts status = %d, body=%s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "audio/wav" {
		t.Errorf("/api/tts Content-Type = %q", ct)
	}
	parsed, err := parseWAV(rec.Body.Bytes())
	if err != nil || string(parsed.PCM) != wantPCM {
		t.Errorf("/api/tts WAV = %x, err=%v; want PCM %x", rec.Body.Bytes(), err, wantPCM)
	}

	req = httptest.NewRequest(http.MethodPost, "/api/tts/stream", strings.NewReader(`{"text":"你好"}`))
	rec = httptest.NewRecorder()
	b.handleUITTSStream(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("/api/tts/stream status = %d, body=%s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("X-Audio-Sample-Rate"); got != "44100" {
		t.Errorf("stream rate header = %q", got)
	}
	if rec.Body.String() != wantPCM {
		t.Errorf("stream body = %x, want %x", rec.Body.Bytes(), []byte(wantPCM))
	}
}

// 确认 context 取消在 http 流路径下仍会中止读取（原有行为不回归）。
func TestHTTPStreamContextCancel(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer srv.Close()
	// 先释放 handler，再关闭 httptest.Server，避免 Close 等待一个只等客户端断开
	// 而服务端 context 尚未传播的 handler。
	defer close(release)
	b := makeBridge(srv.URL+"/asr", "sensevoice", srv.URL+"/tts", "melotts", "zh_CN", testSettings(t))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := b.openTTSStream(ctx, "x")
		done <- err
	}()
	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("fake stream server not reached")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("openTTSStream did not return after context cancel")
	}
}
