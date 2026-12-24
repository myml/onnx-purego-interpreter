package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/vad"
)

const (
	protocolVersion = "1.12.0"
	maxEventBytes   = 64 << 20
)

// ---------------------------------------------------------------------------
// Wyoming protocol events
// ---------------------------------------------------------------------------

type inHeader struct {
	Type          string          `json:"type"`
	Version       string          `json:"version"`
	Data          json.RawMessage `json:"data"`
	DataLength    *int            `json:"data_length"`
	PayloadLength *int            `json:"payload_length"`
}

type outHeader struct {
	Type          string `json:"type"`
	Version       string `json:"version"`
	DataLength    int    `json:"data_length,omitempty"`
	PayloadLength int    `json:"payload_length,omitempty"`
}

type event struct {
	Type    string
	Data    map[string]any
	Payload []byte
}

func readEvent(r *bufio.Reader) (*event, error) {
	line, err := r.ReadBytes('\n')
	if err != nil {
		return nil, err
	}
	var h inHeader
	if err := json.Unmarshal(line, &h); err != nil {
		return nil, fmt.Errorf("invalid header: %w", err)
	}
	if h.Type == "" {
		return nil, errors.New("missing event type")
	}
	e := &event{Type: h.Type, Data: map[string]any{}}
	if len(h.Data) > 0 {
		var m map[string]any
		if err := json.Unmarshal(h.Data, &m); err != nil {
			return nil, fmt.Errorf("invalid inline data: %w", err)
		}
		for k, v := range m {
			e.Data[k] = v
		}
	}
	if h.DataLength != nil && *h.DataLength > 0 {
		if *h.DataLength > maxEventBytes {
			return nil, errors.New("data too large")
		}
		buf := make([]byte, *h.DataLength)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, fmt.Errorf("reading data: %w", err)
		}
		var m map[string]any
		if err := json.Unmarshal(buf, &m); err != nil {
			return nil, fmt.Errorf("invalid data: %w", err)
		}
		for k, v := range m {
			e.Data[k] = v
		}
	}
	if h.PayloadLength != nil && *h.PayloadLength > 0 {
		if *h.PayloadLength > maxEventBytes {
			return nil, errors.New("payload too large")
		}
		e.Payload = make([]byte, *h.PayloadLength)
		if _, err := io.ReadFull(r, e.Payload); err != nil {
			return nil, fmt.Errorf("reading payload: %w", err)
		}
	}
	return e, nil
}

// ---------------------------------------------------------------------------
// Info structures
// ---------------------------------------------------------------------------

type attribution struct {
	Name string `json:"name"`
	URL  string `json:"url"`
}

type asrModel struct {
	Name        string      `json:"name"`
	Attribution attribution `json:"attribution"`
	Installed   bool        `json:"installed"`
	Description string      `json:"description"`
	Version     string      `json:"version"`
	Languages   []string    `json:"languages"`
}

type asrProgram struct {
	Name                         string      `json:"name"`
	Attribution                  attribution `json:"attribution"`
	Installed                    bool        `json:"installed"`
	Description                  string      `json:"description"`
	Version                      string      `json:"version"`
	Models                       []asrModel  `json:"models"`
	SupportsTranscriptStreaming  bool        `json:"supports_transcript_streaming"`
	RequiresExternalVad          bool        `json:"requires_external_vad"`
	PrefersAutoGainEnabled       bool        `json:"prefers_auto_gain_enabled"`
	PrefersNoiseReductionEnabled bool        `json:"prefers_noise_reduction_enabled"`
}

type ttsVoiceSpeaker struct {
	Name string `json:"name"`
}

type ttsVoice struct {
	Name        string            `json:"name"`
	Attribution attribution       `json:"attribution"`
	Installed   bool              `json:"installed"`
	Description string            `json:"description"`
	Version     string            `json:"version"`
	Languages   []string          `json:"languages"`
	Speakers    []ttsVoiceSpeaker `json:"speakers"`
}

type ttsProgram struct {
	Name                        string      `json:"name"`
	Attribution                 attribution `json:"attribution"`
	Installed                   bool        `json:"installed"`
	Description                 string      `json:"description"`
	Version                     string      `json:"version"`
	Voices                      []ttsVoice  `json:"voices"`
	SupportsSynthesizeStreaming bool        `json:"supports_synthesize_streaming"`
}

type infoData struct {
	Asr    []asrProgram `json:"asr"`
	Tts    []ttsProgram `json:"tts"`
	Handle []any        `json:"handle"`
	Intent []any        `json:"intent"`
	Wake   []any        `json:"wake"`
	Mic    []any        `json:"mic"`
	Snd    []any        `json:"snd"`
}

func buildInfo() infoData {
	// A generous set of language tags; Home Assistant (and its frontend)
	// may use different valid BCP-47 forms for Simplified Chinese.
	langs := []string{"zh-CN", "zh-Hans", "zh", "zh_CN", "en-US", "en", "en_US"}

	funasrAttr := attribution{
		Name: "FunASR",
		URL:  "https://github.com/modelscope/FunASR",
	}
	meloAttr := attribution{
		Name: "MeloTTS",
		URL:  "https://github.com/myshell-ai/MeloTTS",
	}

	return infoData{
		Asr: []asrProgram{{
			Name:        "FunASR",
			Attribution: funasrAttr,
			Installed:   true,
			Description: "FunASR SenseVoice-Small speech recognition on N150",
			Version:     "1.4.29",
			Models: []asrModel{{
				Name:        "sensevoice",
				Attribution: funasrAttr,
				Installed:   true,
				Description: "SenseVoice-Small via FunASR OpenAI server",
				Version:     "1.4.29",
				Languages:   langs,
			}},
			SupportsTranscriptStreaming:  false,
			RequiresExternalVad:          true,
			PrefersAutoGainEnabled:       true,
			PrefersNoiseReductionEnabled: true,
		}},
		Tts: []ttsProgram{{
			Name:        "MeloTTS",
			Attribution: meloAttr,
			Installed:   true,
			Description: "MeloTTS Chinese/English speech synthesis on N150",
			Version:     "sherpa-onnx 2.0.4",
			Voices: []ttsVoice{{
				Name:        "zh_CN",
				Attribution: meloAttr,
				Installed:   true,
				Description: "MeloTTS Chinese/English voice",
				Version:     "sherpa-onnx 2.0.4",
				Languages:   langs,
				Speakers:    []ttsVoiceSpeaker{},
			}},
			SupportsSynthesizeStreaming: true,
		}},
		Handle: []any{},
		Intent: []any{},
		Wake:   []any{},
		Mic:    []any{},
		Snd:    []any{},
	}
}

// ---------------------------------------------------------------------------
// Audio helpers
// ---------------------------------------------------------------------------

type audioFormat struct {
	Rate     int
	Width    int // bytes per sample
	Channels int
}

type wavData struct {
	Format audioFormat
	PCM    []byte
}

func encodeWAV(pcm []byte, f audioFormat) ([]byte, error) {
	if f.Rate <= 0 || f.Width <= 0 || f.Channels <= 0 {
		return nil, fmt.Errorf("invalid audio format: %+v", f)
	}
	if f.Width != 2 {
		return nil, fmt.Errorf("unsupported sample width: %d", f.Width)
	}
	blockAlign := f.Width * f.Channels
	byteRate := f.Rate * blockAlign
	var b bytes.Buffer
	b.Grow(44 + len(pcm))
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(36+len(pcm)))
	b.WriteString("WAVE")
	b.WriteString("fmt ")
	binary.Write(&b, binary.LittleEndian, uint32(16))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint16(f.Channels))
	binary.Write(&b, binary.LittleEndian, uint32(f.Rate))
	binary.Write(&b, binary.LittleEndian, uint32(byteRate))
	binary.Write(&b, binary.LittleEndian, uint16(blockAlign))
	binary.Write(&b, binary.LittleEndian, uint16(f.Width*8))
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, uint32(len(pcm)))
	b.Write(pcm)
	return b.Bytes(), nil
}

func parseWAV(data []byte) (*wavData, error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, errors.New("not a RIFF/WAVE file")
	}
	var f audioFormat
	var haveFmt bool
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		bodyStart := pos + 8
		bodyEnd := bodyStart + size
		if bodyEnd > len(data) || size < 0 {
			return nil, errors.New("truncated WAV chunk")
		}
		switch id {
		case "fmt ":
			if size < 16 {
				return nil, errors.New("short WAV fmt chunk")
			}
			audioFormatTag := binary.LittleEndian.Uint16(data[bodyStart : bodyStart+2])
			if audioFormatTag != 1 {
				return nil, fmt.Errorf("unsupported WAV format tag: %d", audioFormatTag)
			}
			f.Channels = int(binary.LittleEndian.Uint16(data[bodyStart+2 : bodyStart+4]))
			f.Rate = int(binary.LittleEndian.Uint32(data[bodyStart+4 : bodyStart+8]))
			bits := int(binary.LittleEndian.Uint16(data[bodyStart+14 : bodyStart+16]))
			f.Width = bits / 8
			if f.Width != 2 {
				return nil, fmt.Errorf("unsupported WAV sample width: %d bits", bits)
			}
			haveFmt = true
		case "data":
			if !haveFmt {
				return nil, errors.New("WAV data before fmt")
			}
			chunk := data[bodyStart:bodyEnd]
			pcm := make([]byte, len(chunk))
			copy(pcm, chunk)
			return &wavData{Format: f, PCM: pcm}, nil
		}
		// chunks are word-aligned
		if size&1 == 1 {
			bodyEnd++
		}
		pos = bodyEnd
	}
	return nil, errors.New("WAV data chunk not found")
}

// ---------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------

type bridge struct {
	asrURL       string
	asrModel     string
	ttsURL       string
	ttsStreamURL string
	ttsModel     string
	ttsVoice     string

	asrClient *http.Client
	ttsClient *http.Client

	asrMu sync.Mutex
	ttsMu sync.Mutex
	// asrSem/ttsSem 是面向 Web UI 的非阻塞并发保护；重计算仍由 asrMu/ttsMu 串行化。
	// 用 1 个槽位拒绝并发排队，避免多请求同时堆积临时文件/推理等待；Wyoming 路径不经过这里。
	asrSem chan struct{}
	ttsSem chan struct{}
	// Web UI 的流式 ASR 会话：会话管理、VAD 分段与 PCM 缓冲都放在 bridge 内。
	asrStreamVAD vad.Config
	streamMu     sync.Mutex
	streams      map[string]*asrStreamSession
	settings     *settingsStore

	// 后端选择：默认 "http" 保持原 OpenAI/FunASR 服务行为；"go" 时在进程内
	// 直接调用 tts/melotts 或 stt/sensevoice（见 go_backends.go）。
	asrBackend string
	ttsBackend string
	goState    *goBackendState
}

func makeBridge(asrURL, asrModel, ttsURL, ttsModel, ttsVoice string, settings *settingsStore) *bridge {
	return &bridge{
		asrURL:       asrURL,
		asrModel:     asrModel,
		ttsURL:       ttsURL,
		ttsStreamURL: strings.TrimRight(ttsURL, "/") + "/stream",
		ttsModel:     ttsModel,
		ttsVoice:     ttsVoice,
		asrClient:    &http.Client{Timeout: 180 * time.Second},
		ttsClient:    &http.Client{Timeout: 300 * time.Second},
		settings:     settings,
		asrSem:       make(chan struct{}, 1),
		ttsSem:       make(chan struct{}, 1),
		streams:      make(map[string]*asrStreamSession),
		// 默认保持原有 HTTP 后端；main 中可由 -asr-backend/-tts-backend 改为 go。
		asrBackend: "http",
		ttsBackend: "http",
	}
}

func (b *bridge) transcribe(pcm []byte, f audioFormat) (string, error) {
	return b.transcribeContext(context.Background(), pcm, f)
}

// transcribeContext 允许 UI 请求在客户端断开/超时时取消 HTTP 后端等待；
// Go 后端本身是同步推理，取消只能在调用前/后检查（重活由 asrMu + asrSem 保护）。
func (b *bridge) transcribeContext(parent context.Context, pcm []byte, f audioFormat) (string, error) {
	if parent == nil {
		parent = context.Background()
	}
	if b.asrBackend == "go" {
		if err := parent.Err(); err != nil {
			return "", err
		}
		text, err := b.transcribeGo(pcm, f)
		if err != nil {
			return "", err
		}
		if err := parent.Err(); err != nil {
			return "", err
		}
		return text, nil
	}
	wav, err := encodeWAV(pcm, f)
	if err != nil {
		return "", err
	}
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	part, err := mw.CreateFormFile("file", "audio.wav")
	if err != nil {
		return "", err
	}
	if _, err := part.Write(wav); err != nil {
		return "", err
	}
	if err := mw.WriteField("model", b.asrModel); err != nil {
		return "", err
	}
	if err := mw.Close(); err != nil {
		return "", err
	}

	b.asrMu.Lock()
	defer b.asrMu.Unlock()

	ctx, cancel := context.WithTimeout(parent, 180*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.asrURL, &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Accept", "application/json")
	resp, err := b.asrClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("ASR backend HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(payload)))
	}
	var out struct {
		Text  string `json:"text"`
		Error any    `json:"error"`
	}
	if err := json.Unmarshal(payload, &out); err != nil {
		return "", fmt.Errorf("invalid ASR response: %w", err)
	}
	return out.Text, nil
}

func (b *bridge) synthesize(text string) (*wavData, error) {
	current := b.settings.Get()
	return b.synthesizeWithOptions(text, current.Speed, current.SilenceScale)
}

func (b *bridge) synthesizeWithOptions(text string, speed, silenceScale float64) (*wavData, error) {
	if b.ttsBackend == "go" {
		return b.synthesizeGo(text, speed, silenceScale)
	}
	requestBody, err := json.Marshal(map[string]any{
		"model":           b.ttsModel,
		"input":           text,
		"voice":           b.ttsVoice,
		"response_format": "wav",
		"speed":           speed,
		"silence_scale":   silenceScale,
	})
	if err != nil {
		return nil, err
	}

	b.ttsMu.Lock()
	defer b.ttsMu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.ttsURL, bytes.NewReader(requestBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "audio/wav")
	resp, err := b.ttsClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("TTS backend HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(payload)))
	}
	return parseWAV(payload)
}

type ttsStream struct {
	body   io.ReadCloser
	format audioFormat
}

func (s *ttsStream) Close() error {
	return s.body.Close()
}

// openTTSStream starts a raw PCM stream from the MeloTTS callback endpoint.
// Python serializes generation with its own model lock, so this path does not
// hold the Go-side ttsMu for the lifetime of the stream.
func (b *bridge) openTTSStream(ctx context.Context, text string) (*ttsStream, error) {
	if b.ttsBackend == "go" {
		return b.openGoTTSStream(ctx, text)
	}
	current := b.settings.Get()
	requestBody, err := json.Marshal(map[string]any{
		"model":           b.ttsModel,
		"input":           text,
		"voice":           b.ttsVoice,
		"response_format": "pcm",
		"speed":           current.Speed,
		"silence_scale":   current.SilenceScale,
	})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.ttsStreamURL, bytes.NewReader(requestBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "audio/pcm")
	resp, err := b.ttsClient.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		payload, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		_ = resp.Body.Close()
		return nil, fmt.Errorf("TTS stream backend HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(payload)))
	}
	return &ttsStream{
		body:   resp.Body,
		format: parsePCMFormat(resp.Header),
	}, nil
}

func parsePCMFormat(header http.Header) audioFormat {
	format := audioFormat{Rate: 44100, Width: 2, Channels: 1}
	if value := header.Get("X-Audio-Sample-Rate"); value != "" {
		if rate, err := strconv.Atoi(value); err == nil && rate > 0 {
			format.Rate = rate
		}
	}
	if value := header.Get("X-Audio-Width"); value != "" {
		if width, err := strconv.Atoi(value); err == nil && width > 0 {
			format.Width = width
		}
	}
	if value := header.Get("X-Audio-Channels"); value != "" {
		if channels, err := strconv.Atoi(value); err == nil && channels > 0 {
			format.Channels = channels
		}
	}
	return format
}

// readFirstPCM blocks until the first audio is available, so callers can
// report backend startup failures before committing to a streaming response.
func readFirstPCM(reader io.Reader) ([]byte, error) {
	buf := make([]byte, 4096)
	n, err := io.ReadFull(reader, buf)
	if n > 0 {
		return append([]byte(nil), buf[:n]...), nil
	}
	if err != nil {
		return nil, err
	}
	return nil, io.ErrUnexpectedEOF
}

func readRestPCM(reader io.Reader, onChunk func([]byte) error) error {
	buf := make([]byte, 4096)
	for {
		n, err := io.ReadFull(reader, buf)
		if n > 0 {
			if chunkErr := onChunk(buf[:n]); chunkErr != nil {
				return chunkErr
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				return nil
			}
			return err
		}
	}
}

// ---------------------------------------------------------------------------
// Connection handling
// ---------------------------------------------------------------------------

type connState struct {
	r *bufio.Reader
	w *bufio.Writer

	b *bridge

	asrActive bool
	asrFormat audioFormat
	asrPCM    bytes.Buffer

	ttsStreaming bool
	ttsStreamed  bool
	ttsText      strings.Builder
}

func (c *connState) sendEvent(typ string, data any, payload []byte) error {
	var dataBytes []byte
	if data != nil {
		var err error
		dataBytes, err = json.Marshal(data)
		if err != nil {
			return err
		}
	}
	h := outHeader{Type: typ, Version: protocolVersion}
	if len(dataBytes) > 0 {
		h.DataLength = len(dataBytes)
	}
	if len(payload) > 0 {
		h.PayloadLength = len(payload)
	}
	line, err := json.Marshal(h)
	if err != nil {
		return err
	}
	if _, err := c.w.Write(line); err != nil {
		return err
	}
	if err := c.w.WriteByte('\n'); err != nil {
		return err
	}
	if len(dataBytes) > 0 {
		if _, err := c.w.Write(dataBytes); err != nil {
			return err
		}
	}
	if len(payload) > 0 {
		if _, err := c.w.Write(payload); err != nil {
			return err
		}
	}
	return c.w.Flush()
}

func (c *connState) sendError(text string) {
	log.Printf("request error: %s", text)
	_ = c.sendEvent("error", map[string]any{"text": text}, nil)
}

func getString(data map[string]any, key string) string {
	if v, ok := data[key]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}

func getInt(data map[string]any, key string, def int) int {
	if v, ok := data[key]; ok {
		if n, ok := v.(float64); ok {
			return int(n)
		}
	}
	return def
}

func (c *connState) handle(e *event) error {
	switch e.Type {
	case "describe":
		return c.sendEvent("info", buildInfo(), nil)
	case "select-program":
		// Selection is done by the single program in each domain. Accept and
		// continue; the protocol defines no response for this event.
		log.Printf("selected program: %s", getString(e.Data, "name"))
		return nil
	case "ping":
		text := getString(e.Data, "text")
		return c.sendEvent("pong", map[string]any{"text": text}, nil)
	case "transcribe":
		c.asrActive = true
		c.asrPCM.Reset()
		return nil
	case "audio-start":
		if c.asrFormat.Rate == 0 || !c.asrActive {
			c.asrPCM.Reset()
		}
		c.asrActive = true
		c.asrFormat = audioFormat{
			Rate:     getInt(e.Data, "rate", 16000),
			Width:    getInt(e.Data, "width", 2),
			Channels: getInt(e.Data, "channels", 1),
		}
		return nil
	case "audio-chunk":
		if c.asrActive && len(e.Payload) > 0 {
			if c.asrPCM.Len()+len(e.Payload) > 32<<20 {
				c.sendError("audio input too long")
				c.asrActive = false
				c.asrPCM.Reset()
				return nil
			}
			c.asrPCM.Write(e.Payload)
		}
		return nil
	case "audio-stop":
		if !c.asrActive {
			return nil
		}
		c.asrActive = false
		pcm := append([]byte(nil), c.asrPCM.Bytes()...)
		c.asrPCM.Reset()
		text, err := c.b.transcribe(pcm, c.asrFormat)
		if err != nil {
			c.sendError(err.Error())
			return nil
		}
		return c.sendEvent("transcript", map[string]any{"text": text}, nil)
	case "synthesize":
		text := getString(e.Data, "text")
		if c.ttsStreaming {
			if strings.TrimSpace(text) == "" {
				text = c.ttsText.String()
			}
			if strings.TrimSpace(text) == "" || c.ttsStreamed {
				return nil
			}
			c.ttsStreamed = true
			if err := c.speak(text); err != nil {
				c.sendError(err.Error())
			}
			return nil
		}
		if err := c.speak(text); err != nil {
			c.sendError(err.Error())
		}
		return nil
	case "synthesize-start":
		c.ttsStreaming = true
		c.ttsStreamed = false
		c.ttsText.Reset()
		return nil
	case "synthesize-chunk":
		if c.ttsStreaming {
			c.ttsText.WriteString(getString(e.Data, "text"))
		}
		return nil
	case "synthesize-stop":
		if !c.ttsStreaming {
			return nil
		}
		c.ttsStreaming = false
		text := c.ttsText.String()
		c.ttsText.Reset()
		if !c.ttsStreamed && strings.TrimSpace(text) != "" {
			if err := c.speak(text); err != nil {
				c.ttsStreamed = false
				c.sendError(err.Error())
				return nil
			}
		}
		c.ttsStreamed = false
		return c.sendEvent("synthesize-stopped", nil, nil)
	case "error":
		log.Printf("client error event: %s", getString(e.Data, "text"))
		return nil
	default:
		log.Printf("ignored event type: %s", e.Type)
		return nil
	}
}

func (c *connState) speak(text string) error {
	if strings.TrimSpace(text) == "" {
		return errors.New("empty text")
	}
	stream, err := c.b.openTTSStream(context.Background(), text)
	if err != nil {
		return err
	}
	defer stream.Close()

	first, err := readFirstPCM(stream.body)
	if err != nil {
		return err
	}
	format := stream.format
	if err := c.sendEvent("audio-start", map[string]any{
		"rate":      format.Rate,
		"width":     format.Width,
		"channels":  format.Channels,
		"timestamp": nil,
	}, nil); err != nil {
		return err
	}
	sendPCM := func(chunk []byte) error {
		return c.sendEvent("audio-chunk", map[string]any{
			"rate":      format.Rate,
			"width":     format.Width,
			"channels":  format.Channels,
			"timestamp": nil,
		}, chunk)
	}
	if err := sendPCM(first); err != nil {
		return err
	}
	if err := readRestPCM(stream.body, sendPCM); err != nil {
		return err
	}
	return c.sendEvent("audio-stop", map[string]any{"timestamp": nil}, nil)
}

func handleConn(conn net.Conn, b *bridge) {
	defer conn.Close()
	c := &connState{
		r: bufio.NewReaderSize(conn, 64<<10),
		w: bufio.NewWriterSize(conn, 64<<10),
		b: b,
	}
	for {
		e, err := readEvent(c.r)
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed) {
				return
			}
			log.Printf("connection read error: %v", err)
			return
		}
		if err := c.handle(e); err != nil {
			log.Printf("connection write/backend error: %v", err)
			return
		}
	}
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

func main() {
	listenAddr := flag.String("listen", "0.0.0.0:10300", "Wyoming listen address")
	uiListen := flag.String("ui-listen", "0.0.0.0:7860", "HTTP web UI listen address")
	asrURL := flag.String("asr-url", "http://127.0.0.1:8001/v1/audio/transcriptions", "FunASR OpenAI transcription URL (http ASR backend)")
	asrModel := flag.String("asr-model", "sensevoice", "FunASR model name (http ASR backend); SenseVoice selection auto|fp32|int8 (go ASR backend; default sensevoice=auto)")
	ttsURL := flag.String("tts-url", "http://127.0.0.1:7861/v1/audio/speech", "MeloTTS OpenAI speech URL (http TTS backend)")
	ttsModel := flag.String("tts-model", "melotts", "TTS model name (http TTS backend)")
	ttsVoice := flag.String("tts-voice", "zh_CN", "TTS voice name (http TTS backend)")
	ttsBackend := flag.String("tts-backend", "http", "TTS backend: http (OpenAI/MeloTTS service) or go (in-process tts/melotts)")
	asrBackend := flag.String("asr-backend", "http", "ASR backend: http (FunASR OpenAI service) or go (in-process stt/sensevoice)")
	melottsDir := flag.String("melotts-dir", "/opt/light-tts/models/vits-melo-tts-zh_en", "MeloTTS model directory (go TTS backend: model.onnx, lexicon.txt, tokens.txt, *.fst)")
	sensevoiceDir := flag.String("sensevoice-dir", "/opt/asr-go/models/sensevoice", "SenseVoice model directory (go ASR backend: model.onnx or model.int8.onnx, tokens.txt)")
	asrVAD := flag.Bool("asr-vad", true, "go ASR long-audio segmentation (Silero VAD + energy fallback); default true; false disables segmentation (whole audio, high memory for long audio)")
	vadModel := flag.String("vad-model", "", "Silero VAD v5 ONNX model path for go ASR; empty = auto-discover near -sensevoice-dir, else energy fallback")
	vadMaxSeconds := flag.Float64("vad-max-seconds", 10.0, "max segment seconds for go ASR long-audio segmentation (2-15; default 10; N150 recommend <=10)")
	settingsFile := flag.String("settings-file", "/var/lib/wyoming-bridge/settings.json", "Persistent TTS settings file")
	flag.Parse()

	settings, err := newSettingsStore(*settingsFile)
	if err != nil {
		log.Fatalf("settings store: %v", err)
	}
	initialSettings := settings.Get()
	log.Printf("TTS settings: speed=%.2f silence_scale=%.2f (%s)", initialSettings.Speed, initialSettings.SilenceScale, *settingsFile)

	b := makeBridge(*asrURL, *asrModel, *ttsURL, *ttsModel, *ttsVoice, settings)
	if err := configureGoBackends(b, *ttsBackend, *asrBackend, *melottsDir, *sensevoiceDir, *asrModel, goBackendOptions{
		VADEnabled:    asrVAD,
		VADModelPath:  *vadModel,
		VADMaxSeconds: *vadMaxSeconds,
	}); err != nil {
		log.Fatalf("backend configuration: %v", err)
	}
	if *uiListen != "" {
		go startUI(*uiListen, b)
	}
	log.Printf("wyoming bridge listening on %s", *listenAddr)
	ln, err := net.Listen("tcp", *listenAddr)
	if err != nil {
		log.Fatalf("listen: %v", err)
	}
	defer ln.Close()

	for {
		conn, err := ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return
			}
			log.Printf("accept error: %v", err)
			continue
		}
		go handleConn(conn, b)
	}
}
