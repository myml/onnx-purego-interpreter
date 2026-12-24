// voice-api 是纯 Go 的 OpenAI 兼容语音 API 服务，用于替换 wyoming-bridge 的 ASR/TTS 后端：
//
//	POST /v1/audio/speech           OpenAI TTS（JSON -> WAV，audio/wav）
//	POST /v1/audio/speech/stream    句级流式 TTS（JSON -> 原始 s16le PCM + X-Audio-* 头）
//	POST /v1/audio/transcriptions    OpenAI STT（multipart file WAV + model -> {"text":...}）
//	GET  /health                    后端启用/加载状态
//
// 两个后端（tts/melotts、stt/sensevoice）都默认**懒加载**；可用 -enable-tts/-enable-asr 独立关闭，
// 也可用 -preload 在启动时加载。用法、bridge 配置、内存与性能限制见同目录 README.md。
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	cfg, err := parseFlags(os.Args[1:], os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "voice-api:", err)
		os.Exit(2)
	}
	if err := run(cfg); err != nil {
		fmt.Fprintln(os.Stderr, "voice-api:", err)
		os.Exit(1)
	}
}

// run 校验配置、构建 app、启动 HTTP 服务并处理优雅退出。
func run(cfg config) error {
	if err := validateConfig(&cfg); err != nil {
		return err
	}
	logger := log.New(os.Stderr, "voice-api: ", log.LstdFlags)
	a := newApp(cfg)
	a.logger = logger

	if cfg.Preload {
		t0 := time.Now()
		if err := a.Warm(); err != nil {
			return fmt.Errorf("preload: %w", err)
		}
		logger.Printf("preloaded enabled backends in %s (tts=%v asr=%v)", time.Since(t0).Round(time.Millisecond), cfg.EnableTTS, cfg.EnableASR)
	}
	if cfg.EnableTTS && cfg.EnableASR {
		model := strings.ToLower(strings.TrimSpace(cfg.ASRModel))
		if model == "" || model == "auto" || model == "fp32" {
			logger.Printf("warning: TTS and ASR both enabled with ASR model %q; on 8 GB hosts (N150) use -asr-model int8 or run TTS/ASR as separate processes (see README)", cfg.ASRModel)
		}
	}

	srv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           a.routes(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
		ErrorLog:          logger,
		// 不设置 WriteTimeout：TTS 合成（首句前）与 ASR 推理可能耗时数十秒，且流式响应需要长期写。
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe() }()

	mode := "lazy"
	if cfg.Preload {
		mode = "preload"
	}
	logger.Printf("listening on http://%s (tts=%v asr=%v, loading=%s, asr-model=%s itn=%v language=%s)",
		cfg.Listen, cfg.EnableTTS, cfg.EnableASR, mode, cfg.ASRModel, cfg.ASRITN, cfg.ASRLanguage)

	select {
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
		stop()
		logger.Printf("shutting down (waiting up to 10s for in-flight requests)...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			_ = srv.Close()
		}
		err := <-errCh
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	}
}
