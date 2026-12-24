// Package wav 提供最小的 16-bit PCM WAV 读取工具，仅供 stt/sensevoice 的测试与示例 CLI 使用。
//
// 只支持 SenseVoice 前端要求的输入：16 kHz、单声道（或可下混为单声道的立体声）、16-bit PCM。
// 不处理浮点 WAV、24/32-bit、压缩格式或其它采样率；也不做重采样——非 16 kHz 请调用方先转换。
package wav

import (
	"encoding/binary"
	"fmt"
	"os"
)

// ReadInt16 读取 WAV 文件，返回交错的 int16 样本（单声道；立体声会按声道平均）。
// 仅接受 16 kHz / 16-bit PCM。
func ReadInt16(path string) ([]int16, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, fmt.Errorf("wav: %q: not a RIFF/WAVE file", path)
	}

	var (
		haveFmt       bool
		audioFormat   uint16
		channels      uint16
		sampleRate    uint32
		bitsPerSample uint16
		payload       []byte
	)
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		size := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		pos += 8
		if size < 0 || pos+size > len(data) {
			return nil, fmt.Errorf("wav: %q: truncated chunk %q", path, id)
		}
		body := data[pos : pos+size]
		pos += size
		if size%2 == 1 && pos < len(data) {
			pos++ // RIFF 块按 2 字节对齐
		}
		switch id {
		case "fmt ":
			if len(body) < 16 {
				return nil, fmt.Errorf("wav: %q: short fmt chunk", path)
			}
			audioFormat = binary.LittleEndian.Uint16(body[0:2])
			channels = binary.LittleEndian.Uint16(body[2:4])
			sampleRate = binary.LittleEndian.Uint32(body[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(body[14:16])
			haveFmt = true
		case "data":
			payload = body
		}
	}
	if !haveFmt {
		return nil, fmt.Errorf("wav: %q: missing fmt chunk", path)
	}
	if audioFormat != 1 {
		return nil, fmt.Errorf("wav: %q: unsupported audio format %d (only PCM=1)", path, audioFormat)
	}
	if bitsPerSample != 16 {
		return nil, fmt.Errorf("wav: %q: unsupported bits per sample %d (only 16-bit)", path, bitsPerSample)
	}
	if sampleRate != 16000 {
		return nil, fmt.Errorf("wav: %q: unsupported sample rate %d (only 16000 Hz; resample first)", path, sampleRate)
	}
	if channels == 0 {
		return nil, fmt.Errorf("wav: %q: zero channels", path)
	}
	if len(payload)%(2*int(channels)) != 0 {
		return nil, fmt.Errorf("wav: %q: data size %d is not a multiple of frame size", path, len(payload))
	}

	frames := len(payload) / (2 * int(channels))
	out := make([]int16, frames)
	if channels == 1 {
		for i := 0; i < frames; i++ {
			out[i] = int16(binary.LittleEndian.Uint16(payload[i*2 : i*2+2]))
		}
		return out, nil
	}
	// 多声道：按帧求平均后取整。
	for i := 0; i < frames; i++ {
		var sum int32
		for c := 0; c < int(channels); c++ {
			off := (i*int(channels) + c) * 2
			sum += int32(int16(binary.LittleEndian.Uint16(payload[off : off+2])))
		}
		out[i] = int16(sum / int32(channels))
	}
	return out, nil
}

// Read 读取 WAV 并返回归一化到 [-1,1) 的 float32 单声道 PCM（16 kHz）。
func Read(path string) ([]float32, error) {
	s16, err := ReadInt16(path)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(s16))
	for i, v := range s16 {
		out[i] = float32(v) / 32768.0
	}
	return out, nil
}
