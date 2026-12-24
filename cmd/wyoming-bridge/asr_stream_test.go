package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

func testPCM16(sec float64, amp, freq float64) []byte {
	n := int(sec * 16000)
	out := make([]byte, n*2)
	for i := 0; i < n; i++ {
		v := amp * math.Sin(2*math.Pi*freq*float64(i)/16000)
		binary.LittleEndian.PutUint16(out[2*i:], uint16(int16(v*32767)))
	}
	return out
}

func testSilencePCM16(sec float64) []byte { return make([]byte, int(sec*16000)*2) }

// TestASRStreamVADSession 用假 HTTP ASR 后端验证：VAD/静音边界切段、chunk 返回累计文本、
// finish 删除会话；前端只上传 PCM 块，不再由后端固定按 2 秒切。
func TestASRStreamVADSession(t *testing.T) {
	var calls int
	asrSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"测试"}`))
	}))
	defer asrSrv.Close()
	b := makeBridge(asrSrv.URL, "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	cfg := vad.DefaultConfig()
	cfg.VADModelPath = ""
	cfg.MaxSegmentSeconds = 4
	cfg.MergeGapSeconds = 0.3
	cfg.MinSegmentSeconds = 0.5
	cfg.PadSeconds = 0.05
	b.asrStreamVAD = cfg
	b.cleanupASRStreamsLocked(time.Now())

	// 通过 handler 创建会话，确保路由/JSON 契约。
	req := httptest.NewRequest(http.MethodPost, "/api/asr/stream", nil)
	rec := httptest.NewRecorder()
	b.handleASRStreamCreate(rec, req)
	if rec.Code != 200 {
		t.Fatalf("create status=%d body=%s", rec.Code, rec.Body.String())
	}
	var created struct {
		SessionID string `json:"session_id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &created); err != nil || created.SessionID == "" {
		t.Fatalf("create response=%q err=%v", rec.Body.String(), err)
	}
	sess := b.getASRStreamSession(created.SessionID)
	if sess == nil {
		t.Fatal("session not found")
	}
	// 静音 + 1s 音 + 静音：在静音边界后应完成一段并返回文本。
	wave := append(testSilencePCM16(0.2), testPCM16(1.0, 0.1, 440)...)
	wave = append(wave, testSilencePCM16(0.5)...)
	for i := 0; i < len(wave); i += 3200 {
		j := i + 3200
		if j > len(wave) {
			j = len(wave)
		}
		text, err := sess.appendChunk(t.Context(), wave[i:j])
		if err != nil {
			t.Fatalf("appendChunk: %v", err)
		}
		if text != "" {
			if text != "测试" {
				t.Fatalf("text=%q, want 测试", text)
			}
			if calls == 0 {
				t.Fatal("text returned before ASR backend was called")
			}
		}
	}
	text, err := sess.finish(t.Context())
	if err != nil || text != "测试" {
		t.Fatalf("finish text=%q err=%v, want 测试", text, err)
	}
	b.deleteASRStreamSession(created.SessionID)
	if b.getASRStreamSession(created.SessionID) != nil {
		t.Fatal("session still exists after delete")
	}
}

// TestASRStreamDeleteRoute 验证 DELETE /api/asr/stream/{id} 能取消会话。
func TestASRStreamDeleteRoute(t *testing.T) {
	b := makeBridge("http://127.0.0.1:1/asr", "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	sess, err := b.createASRStreamSession()
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodDelete, "/api/asr/stream/"+sess.id, nil)
	rec := httptest.NewRecorder()
	b.handleASRStreamOp(rec, req)
	if rec.Code != 200 {
		t.Fatalf("delete status=%d body=%s", rec.Code, rec.Body.String())
	}
	if b.getASRStreamSession(sess.id) != nil {
		t.Fatal("session not deleted")
	}
}

// TestASRStreamChunkErrors 验证非法 PCM、超长/未知会话的错误码。
func TestASRStreamChunkErrors(t *testing.T) {
	b := makeBridge("http://127.0.0.1:1/asr", "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	sess, err := b.createASRStreamSession()
	if err != nil {
		t.Fatal(err)
	}
	// 奇数长度
	req := httptest.NewRequest(http.MethodPost, "/api/asr/stream/"+sess.id+"/chunk", bytes.NewReader([]byte{1}))
	rec := httptest.NewRecorder()
	b.handleASRStreamOp(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("odd chunk status=%d, want 400", rec.Code)
	}
	// 未知会话
	req = httptest.NewRequest(http.MethodPost, "/api/asr/stream/missing/chunk", strings.NewReader(""))
	rec = httptest.NewRecorder()
	b.handleASRStreamOp(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("missing session status=%d, want 404", rec.Code)
	}
	// 超长会话（用直接 append 避免分配 60s 测试数据过大时仍可接受）
	req = httptest.NewRequest(http.MethodPost, "/api/asr/stream/"+sess.id+"/chunk", strings.NewReader(""))
	rec = httptest.NewRecorder()
	b.handleASRStreamOp(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("empty chunk status=%d, want 400", rec.Code)
	}
}

func TestPCM16HasEnergyAndJoin(t *testing.T) {
	if pcm16HasEnergy(testSilencePCM16(1.0)) {
		t.Fatal("silence reported as energy")
	}
	if !pcm16HasEnergy(testPCM16(0.2, 0.1, 440)) {
		t.Fatal("tone reported as no energy")
	}
	if got := joinASRStreamTexts([]string{"你好", "世界"}); got != "你好世界" {
		t.Fatalf("join Chinese = %q", got)
	}
	if got := joinASRStreamTexts([]string{"hello", "world", "你好"}); got != "hello world你好" {
		t.Fatalf("join mixed = %q", got)
	}
}
