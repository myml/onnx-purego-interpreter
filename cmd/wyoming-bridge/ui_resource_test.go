package main

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestUIBusyReturns429 验证 UI 的 TTS/ASR 并发槽位被占用时非阻塞拒绝，并带 Retry-After。
func TestUIBusyReturns429(t *testing.T) {
	b := makeBridge("http://127.0.0.1:1/asr", "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	b.asrSem <- struct{}{}
	b.ttsSem <- struct{}{}
	defer func() {
		<-b.asrSem
		<-b.ttsSem
	}()

	for name, handler := range map[string]http.HandlerFunc{
		"asr":        b.handleUIASR,
		"tts":        b.handleUITTS,
		"tts-stream": b.handleUITTSStream,
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/"+name, strings.NewReader("{}"))
		rec := httptest.NewRecorder()
		handler(rec, req)
		if rec.Code != http.StatusTooManyRequests {
			t.Fatalf("%s: status = %d, want 429; body=%s", name, rec.Code, rec.Body.String())
		}
		if got := rec.Header().Get("Retry-After"); got != "1" {
			t.Fatalf("%s: Retry-After = %q, want 1", name, got)
		}
	}
}

// TestUIReleasesSlotOnBadRequest 验证请求失败后并发槽位一定释放，避免一次坏请求永久占满。
func TestUIReleasesSlotOnBadRequest(t *testing.T) {
	b := makeBridge("http://127.0.0.1:1/asr", "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	for name, handler := range map[string]http.HandlerFunc{
		"asr":        b.handleUIASR,
		"tts":        b.handleUITTS,
		"tts-stream": b.handleUITTSStream,
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/"+name, strings.NewReader("{"))
		rec := httptest.NewRecorder()
		handler(rec, req)
		if rec.Code == http.StatusOK {
			t.Fatalf("%s: bad request unexpectedly succeeded", name)
		}
		if len(b.asrSem) != 0 || len(b.ttsSem) != 0 {
			t.Fatalf("%s: semaphore not released: asr=%d tts=%d", name, len(b.asrSem), len(b.ttsSem))
		}
	}
}

// TestTranscribeContextCanceled 验证 UI 请求取消后 HTTP ASR 后端不会继续等待。
func TestTranscribeContextCanceled(t *testing.T) {
	b := makeBridge("http://127.0.0.1:1/asr", "sensevoice", "http://127.0.0.1:1/tts", "melotts", "zh_CN", testSettings(t))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := b.transcribeContext(ctx, []byte{0, 0}, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err == nil {
		t.Fatal("transcribeContext(canceled) = nil error, want canceled")
	}
	if !errors.Is(err, context.Canceled) && !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("transcribeContext(canceled) error = %v, want context canceled", err)
	}
}
