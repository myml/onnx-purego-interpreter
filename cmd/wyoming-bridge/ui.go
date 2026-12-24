package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

//go:embed web/index.html
var indexHTML string

const (
	maxTTSBodyBytes = 64 << 10
	maxUploadBytes  = 25 << 20
	maxAudioSeconds = 60
)

// startUI serves the local web UI and its HTTP APIs. It runs in its own
// goroutine; a failure here is logged and does not take down the Wyoming
// protocol listener.
func startUI(addr string, b *bridge) {
	mux := http.NewServeMux()

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		if r.Method == http.MethodGet {
			_, _ = io.WriteString(w, indexHTML)
		}
	})
	mux.HandleFunc("/api/tts", b.handleUITTS)
	mux.HandleFunc("/api/tts/stream", b.handleUITTSStream)
	mux.HandleFunc("/api/asr", b.handleUIASR)
	mux.HandleFunc("/api/asr/stream", b.handleASRStreamCreate)
	mux.HandleFunc("/api/asr/stream/", b.handleASRStreamOp)
	mux.HandleFunc("/api/settings", b.handleUISettings)

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       120 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    1 << 20,
		// WriteTimeout 保持 0：/api/tts/stream 需要按句持续写出。
	}

	log.Printf("HTTP UI listening on %s", addr)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Printf("HTTP UI error: %v", err)
	}
}

func methodAllowed(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method == method {
		return true
	}
	w.Header().Set("Allow", method)
	writeAPIError(w, http.StatusMethodNotAllowed, "请求方法不支持")
	return false
}

// tryAcquireSlot 非阻塞占用一个并发槽位；nil 通道表示旧测试/未初始化场景，不限制。
func (b *bridge) tryAcquireSlot(sem chan struct{}) bool {
	if sem == nil {
		return true
	}
	select {
	case sem <- struct{}{}:
		return true
	default:
		return false
	}
}

func (b *bridge) releaseSlot(sem chan struct{}) {
	if sem != nil {
		<-sem
	}
}

func writeAPIBusy(w http.ResponseWriter) {
	w.Header().Set("Retry-After", "1")
	writeAPIError(w, http.StatusTooManyRequests, "服务繁忙，请稍后重试")
}

func writeAPIJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeAPIError(w http.ResponseWriter, status int, message string) {
	writeAPIJSON(w, status, map[string]string{"error": message})
}

func (b *bridge) handleUITTS(w http.ResponseWriter, r *http.Request) {
	if !methodAllowed(w, r, http.MethodPost) {
		return
	}
	if !b.tryAcquireSlot(b.ttsSem) {
		writeAPIBusy(w)
		return
	}
	defer b.releaseSlot(b.ttsSem)
	r.Body = http.MaxBytesReader(w, r.Body, maxTTSBodyBytes)
	var request struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		writeAPIError(w, http.StatusBadRequest, "请求内容无效")
		return
	}
	text := strings.TrimSpace(request.Text)
	if text == "" {
		writeAPIError(w, http.StatusBadRequest, "请先输入或识别文字")
		return
	}
	if utf8.RuneCountInString(text) > 1000 {
		writeAPIError(w, http.StatusBadRequest, "文字太长，最多 1000 字")
		return
	}

	wav, err := b.synthesize(text)
	if err != nil {
		log.Printf("UI TTS error: %v", err)
		writeAPIError(w, http.StatusBadGateway, "语音合成服务暂时不可用")
		return
	}
	body, err := encodeWAV(wav.PCM, wav.Format)
	if err != nil {
		log.Printf("UI TTS WAV encode error: %v", err)
		writeAPIError(w, http.StatusInternalServerError, "语音合成结果编码失败")
		return
	}

	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(body)
}

func (b *bridge) handleUITTSStream(w http.ResponseWriter, r *http.Request) {
	if !methodAllowed(w, r, http.MethodPost) {
		return
	}
	if !b.tryAcquireSlot(b.ttsSem) {
		writeAPIBusy(w)
		return
	}
	defer b.releaseSlot(b.ttsSem)
	r.Body = http.MaxBytesReader(w, r.Body, maxTTSBodyBytes)
	var request struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		writeAPIError(w, http.StatusBadRequest, "请求内容无效")
		return
	}
	text := strings.TrimSpace(request.Text)
	if text == "" {
		writeAPIError(w, http.StatusBadRequest, "请先输入或识别文字")
		return
	}
	if utf8.RuneCountInString(text) > 1000 {
		writeAPIError(w, http.StatusBadRequest, "文字太长，最多 1000 字")
		return
	}

	stream, err := b.openTTSStream(r.Context(), text)
	if err != nil {
		log.Printf("UI TTS stream error: %v", err)
		writeAPIError(w, http.StatusBadGateway, "语音合成服务暂时不可用")
		return
	}
	defer stream.Close()

	first, err := readFirstPCM(stream.body)
	if err != nil {
		log.Printf("UI TTS stream first chunk error: %v", err)
		writeAPIError(w, http.StatusBadGateway, "语音合成服务暂时不可用")
		return
	}

	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("X-Audio-Sample-Rate", strconv.Itoa(stream.format.Rate))
	w.Header().Set("X-Audio-Width", strconv.Itoa(stream.format.Width))
	w.Header().Set("X-Audio-Channels", strconv.Itoa(stream.format.Channels))
	w.WriteHeader(http.StatusOK)

	flusher, _ := w.(http.Flusher)
	if _, err := w.Write(first); err != nil {
		log.Printf("UI TTS stream write error: %v", err)
		return
	}
	if flusher != nil {
		flusher.Flush()
	}
	err = readRestPCM(stream.body, func(chunk []byte) error {
		if _, err := w.Write(chunk); err != nil {
			return err
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	})
	if err != nil {
		log.Printf("UI TTS stream interrupted: %v", err)
	}
}

func (b *bridge) handleUIASR(w http.ResponseWriter, r *http.Request) {
	if !methodAllowed(w, r, http.MethodPost) {
		return
	}
	if !b.tryAcquireSlot(b.asrSem) {
		writeAPIBusy(w)
		return
	}
	defer b.releaseSlot(b.asrSem)
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	file, header, err := r.FormFile("file")
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "音频文件过大")
			return
		}
		writeAPIError(w, http.StatusBadRequest, "无法读取音频文件")
		return
	}
	defer file.Close()

	// Keep only a simple extension from the uploaded filename. The uploaded
	// filename is never used as a path or passed to a shell.
	ext := strings.ToLower(filepath.Ext(header.Filename))
	if len(ext) > 8 {
		ext = ""
	}
	for _, c := range ext {
		if c != '.' && !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
			ext = ""
			break
		}
	}

	tmp, err := os.CreateTemp("", "voice-upload-*"+ext)
	if err != nil {
		log.Printf("UI ASR temp file error: %v", err)
		writeAPIError(w, http.StatusInternalServerError, "无法保存音频")
		return
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)

	if _, err := io.Copy(tmp, io.LimitReader(file, maxUploadBytes)); err != nil {
		_ = tmp.Close()
		log.Printf("UI ASR upload read error: %v", err)
		writeAPIError(w, http.StatusInternalServerError, "读取音频失败")
		return
	}
	if err := tmp.Close(); err != nil {
		log.Printf("UI ASR temp close error: %v", err)
		writeAPIError(w, http.StatusInternalServerError, "保存音频失败")
		return
	}
	if info, err := os.Stat(tmpName); err != nil || info.Size() == 0 {
		writeAPIError(w, http.StatusBadRequest, "音频文件为空")
		return
	} else if info.Size() >= maxUploadBytes {
		writeAPIError(w, http.StatusRequestEntityTooLarge, "音频文件过大")
		return
	}

	// go ASR 后端可直接消费 16k/单声道/16-bit PCM WAV，无需 ffmpeg；其它格式
	// （以及 http 后端）继续走原来的 ffmpeg 解码/重采样路径，行为不变。
	var pcm []byte
	if b.asrBackend == "go" && ext == ".wav" {
		if data, readErr := os.ReadFile(tmpName); readErr == nil {
			if decoded, ok := decodeUploadedWAV16kMono(data); ok {
				pcm = decoded
			}
		}
	}
	if pcm == nil {
		ctx, cancel := context.WithTimeout(r.Context(), 45*time.Second)
		defer cancel()
		cmd := exec.CommandContext(
			ctx,
			"ffmpeg",
			"-hide_banner", "-loglevel", "error", "-nostdin",
			"-i", tmpName,
			"-vn", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1",
		)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		var decodeErr error
		pcm, decodeErr = cmd.Output()
		if decodeErr != nil {
			log.Printf("UI ASR audio decode error: %v: %s", decodeErr, strings.TrimSpace(stderr.String()))
			writeAPIError(w, http.StatusBadRequest, "无法解析这段音频，请换一段重新录制")
			return
		}
	}
	if len(pcm) == 0 {
		writeAPIError(w, http.StatusBadRequest, "没有读到音频内容")
		return
	}
	if len(pcm) > maxAudioSeconds*16000*2 {
		writeAPIError(w, http.StatusRequestEntityTooLarge, "录音最长 60 秒")
		return
	}

	if err := r.Context().Err(); err != nil {
		return
	}
	text, err := b.transcribeContext(r.Context(), pcm, audioFormat{Rate: 16000, Width: 2, Channels: 1})
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		log.Printf("UI ASR backend error: %v", err)
		writeAPIError(w, http.StatusBadGateway, "语音识别服务暂时不可用")
		return
	}
	writeAPIJSON(w, http.StatusOK, map[string]any{"text": text})
}

func (b *bridge) handleUISettings(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeAPIJSON(w, http.StatusOK, b.settings.Get())
	case http.MethodPut:
		r.Body = http.MaxBytesReader(w, r.Body, 8<<10)
		var request struct {
			Speed        *float64 `json:"speed"`
			SilenceScale *float64 `json:"silence_scale"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			writeAPIError(w, http.StatusBadRequest, "请求内容无效")
			return
		}
		updated, err := b.settings.Update(func(current ttsSettings) ttsSettings {
			if request.Speed != nil {
				current.Speed = *request.Speed
			}
			if request.SilenceScale != nil {
				current.SilenceScale = *request.SilenceScale
			}
			return current
		})
		if err != nil {
			var validationErr *settingsValidationError
			if errors.As(err, &validationErr) {
				writeAPIError(w, http.StatusBadRequest, validationErr.Error())
				return
			}
			log.Printf("UI settings save error: %v", err)
			writeAPIError(w, http.StatusInternalServerError, "保存设置失败")
			return
		}
		writeAPIJSON(w, http.StatusOK, updated)
	default:
		w.Header().Set("Allow", "GET, PUT")
		writeAPIError(w, http.StatusMethodNotAllowed, "请求方法不支持")
	}
}
