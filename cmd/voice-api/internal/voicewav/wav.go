// Package voicewav 提供 cmd/voice-api 专用的最小 WAV / PCM 编解码（纯 Go，仅标准库）。
//
// 只处理 16-bit PCM、单声道：
//   - TTS 输出：float32 样本 -> 16-bit PCM WAV（44.1 kHz，由 melotts 返回的采样率决定）；
//   - 流式 TTS 输出：float32 样本 -> s16le 原始字节（无 WAV 头）；
//   - ASR 输入：严格 16 kHz、单声道、16-bit PCM 的 WAV -> float32 样本（[-1,1)）。
//
// 不支持的输入（非 16 kHz、立体声、非 16-bit、非 PCM、非 RIFF/WAVE）返回带明确原因的错误；
// 本服务不做重采样/混音，调用方应先用 ffmpeg 等转换（bridge 已按 16 kHz mono WAV 发送）。
package voicewav

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
)

const (
	// SampleRateTTS 是当前 MeloTTS 模型的输出采样率（实际值以合成结果为准，此常量用于文档/测试）。
	SampleRateTTS = 44100
	// SampleRateASR 是 SenseVoice 要求的输入采样率；本服务只接受该采样率的 WAV。
	SampleRateASR = 16000
	// BytesPerSample 是 16-bit PCM 每样本字节数。
	BytesPerSample = 2
	wavHeaderSize  = 44
)

// Float32ToPCM16LE 把单声道 float32 样本（约 [-1,1]）量化为 s16le 字节。
// 超出范围截断到 [-1,1]（-1 -> -32768，+1 -> 32767），NaN 视为 0；使用 round(x*32767)。
func Float32ToPCM16LE(samples []float32) []byte {
	out := make([]byte, len(samples)*BytesPerSample)
	for i, v := range samples {
		var s int32
		switch {
		case math.IsNaN(float64(v)):
			s = 0
		case v >= 1:
			s = 32767
		case v <= -1:
			s = -32768
		default:
			s = int32(math.Round(float64(v) * 32767.0))
		}
		binary.LittleEndian.PutUint16(out[i*2:i*2+2], uint16(int16(s)))
	}
	return out
}

// EncodeWAV16 把单声道 float32 样本编码为 44 字节标准头的 16-bit PCM WAV。
// sampleRate 必须 > 0；采样率/声道由调用方按合成结果传入（MeloTTS 为 44100）。
// 输出为单声道、PCM format tag=1、16-bit，可被 bridge 的 parseWAV 与常见播放器读取。
func EncodeWAV16(samples []float32, sampleRate int) ([]byte, error) {
	if sampleRate <= 0 {
		return nil, fmt.Errorf("voicewav: invalid sample rate %d (must be > 0)", sampleRate)
	}
	if sampleRate > math.MaxInt32/2 {
		return nil, fmt.Errorf("voicewav: invalid sample rate %d (too large)", sampleRate)
	}
	pcm := Float32ToPCM16LE(samples)
	if uint64(len(pcm)) > math.MaxUint32-36 {
		return nil, fmt.Errorf("voicewav: audio too large (%d bytes) for WAV", len(pcm))
	}
	buf := make([]byte, wavHeaderSize+len(pcm))
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+len(pcm)))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16) // fmt chunk size
	binary.LittleEndian.PutUint16(buf[20:22], 1)  // PCM
	binary.LittleEndian.PutUint16(buf[22:24], 1)  // mono
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(sampleRate)*2) // byteRate = rate * channels * 2
	binary.LittleEndian.PutUint16(buf[32:34], 2)                    // blockAlign
	binary.LittleEndian.PutUint16(buf[34:36], 16)                   // bits per sample
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(len(pcm)))
	copy(buf[44:], pcm)
	return buf, nil
}

// DecodeWAV16kMono 解析 WAV 并返回 [-1,1) 的 float32 单声道样本（16 kHz、16-bit PCM）。
//
// 仅接受：RIFF/WAVE、PCM format tag=1、channels=1、sampleRate=16000、bitsPerSample=16。
// 其它情况返回错误，错误信息会列出实际格式（采样率/声道/位深/format tag），便于调用方定位；
// 不重采样、不下混。允许 WAV 含额外块（LIST 等），但要求 data 块存在且长度合法。
func DecodeWAV16kMono(data []byte) ([]float32, error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, errors.New("not a RIFF/WAVE file")
	}
	var (
		haveFmt     bool
		formatTag   uint16
		channels    uint16
		sampleRate  uint32
		bits        uint16
		payload     []byte
		havePayload bool
	)
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		bodyStart := pos + 8
		if size < 0 || bodyStart+size > len(data) {
			return nil, fmt.Errorf("truncated WAV chunk %q (declared size %d, remaining %d bytes)", id, size, len(data)-bodyStart)
		}
		body := data[bodyStart : bodyStart+size]
		switch id {
		case "fmt ":
			if size < 16 {
				return nil, fmt.Errorf("short WAV fmt chunk (%d bytes, need >= 16)", size)
			}
			formatTag = binary.LittleEndian.Uint16(body[0:2])
			channels = binary.LittleEndian.Uint16(body[2:4])
			sampleRate = binary.LittleEndian.Uint32(body[4:8])
			bits = binary.LittleEndian.Uint16(body[14:16])
			haveFmt = true
		case "data":
			payload = body
			havePayload = true
		}
		pos = bodyStart + size
		if size%2 == 1 && pos < len(data) {
			pos++ // RIFF 块 2 字节对齐
		}
	}
	if !haveFmt {
		return nil, errors.New("missing WAV fmt chunk")
	}
	if !havePayload {
		return nil, errors.New("missing WAV data chunk")
	}

	var problems []string
	if formatTag != 1 {
		problems = append(problems, fmt.Sprintf("format tag %d (only PCM=1 is supported)", formatTag))
	}
	if channels != 1 {
		problems = append(problems, fmt.Sprintf("%d channels (need mono)", channels))
	}
	if sampleRate != SampleRateASR {
		problems = append(problems, fmt.Sprintf("%d Hz (need 16000 Hz; resample before upload, this service does not resample)", sampleRate))
	}
	if bits != 16 {
		problems = append(problems, fmt.Sprintf("%d-bit (need 16-bit PCM)", bits))
	}
	if len(problems) > 0 {
		return nil, fmt.Errorf("unsupported WAV (need 16 kHz mono 16-bit PCM): %s", strings.Join(problems, "; "))
	}
	if len(payload)%BytesPerSample != 0 {
		return nil, fmt.Errorf("invalid WAV data chunk: %d bytes is not a multiple of %d (16-bit samples)", len(payload), BytesPerSample)
	}

	out := make([]float32, len(payload)/BytesPerSample)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(payload[i*2:i*2+2]))) / 32768.0
	}
	return out, nil
}
