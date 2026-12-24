package voicewav

import (
	"bytes"
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

// buildTestWAV 构造用于解析测试的 WAV；pcm 为已量化的原始字节。
func buildTestWAV(tag, channels uint16, rate uint32, bits uint16, pcm []byte, extraChunks bool) []byte {
	fmtChunk := make([]byte, 16)
	binary.LittleEndian.PutUint16(fmtChunk[0:2], tag)
	binary.LittleEndian.PutUint16(fmtChunk[2:4], channels)
	binary.LittleEndian.PutUint32(fmtChunk[4:8], rate)
	byteRate := rate * uint32(channels) * uint32(bits/8)
	binary.LittleEndian.PutUint32(fmtChunk[8:12], byteRate)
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
			body = append(body, 0) // RIFF 2 字节对齐
		}
	}
	appendChunk("fmt ", fmtChunk)
	if extraChunks {
		appendChunk("LIST", []byte("odd")) // 奇数长度块，验证 padding 跳过
	}
	appendChunk("data", pcm)
	// 追加一个尾部块，验证解析器能继续跳过（data 之后的块不参与解析）。
	appendChunk("fact", []byte{1, 0, 0, 0})

	out := make([]byte, 12, 12+len(body))
	copy(out[0:4], "RIFF")
	copy(out[8:12], "WAVE")
	binary.LittleEndian.PutUint32(out[4:8], uint32(4+len(body)))
	out = append(out, body...)
	return out
}

// pcm16 把 int16 样本编码为 little-endian 字节。
func pcm16(samples ...int16) []byte {
	out := make([]byte, len(samples)*2)
	for i, s := range samples {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(s))
	}
	return out
}

func TestFloat32ToPCM16LE(t *testing.T) {
	cases := []struct {
		in   float32
		want int16
	}{
		{0, 0},
		{0.5, 16384},   // round(0.5*32767)=round(16383.5)=16384
		{-0.5, -16384}, // round(-16383.5)=-16384
		{0.25, 8192},
		{-0.25, -8192},
		{1, 32767},
		{-1, -32768},
		{1.5, 32767},   // clamp
		{-1.5, -32768}, // clamp
		{float32(math.NaN()), 0},
		{float32(math.Inf(1)), 32767},
		{float32(math.Inf(-1)), -32768},
	}
	for _, tc := range cases {
		got := Float32ToPCM16LE([]float32{tc.in})
		if len(got) != 2 {
			t.Fatalf("len = %d, want 2", len(got))
		}
		v := int16(binary.LittleEndian.Uint16(got))
		if v != tc.want {
			t.Errorf("Float32ToPCM16LE(%v) = %d (bytes %x), want %d", tc.in, v, got, tc.want)
		}
	}
	// 字节序：0.5 -> 16384 = 0x4000 -> little-endian 00 40
	if got := Float32ToPCM16LE([]float32{0.5}); got[0] != 0x00 || got[1] != 0x40 {
		t.Errorf("endianness: got %x, want 0040", got)
	}
	if got := Float32ToPCM16LE(nil); len(got) != 0 {
		t.Errorf("nil samples: len=%d", len(got))
	}
}

func TestEncodeWAV16(t *testing.T) {
	samples := []float32{0, 0.5, -0.5, 1, -1}
	wav, err := EncodeWAV16(samples, 44100)
	if err != nil {
		t.Fatalf("EncodeWAV16: %v", err)
	}
	wantPCM := Float32ToPCM16LE(samples)
	if len(wav) != 44+len(wantPCM) {
		t.Fatalf("wav len = %d, want %d", len(wav), 44+len(wantPCM))
	}
	if string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" || string(wav[12:16]) != "fmt " || string(wav[36:40]) != "data" {
		t.Fatalf("bad RIFF/WAVE headers: % x", wav[:44])
	}
	if got := binary.LittleEndian.Uint32(wav[4:8]); got != uint32(36+len(wantPCM)) {
		t.Errorf("RIFF size = %d, want %d", got, 36+len(wantPCM))
	}
	if got := binary.LittleEndian.Uint32(wav[16:20]); got != 16 {
		t.Errorf("fmt size = %d, want 16", got)
	}
	if got := binary.LittleEndian.Uint16(wav[20:22]); got != 1 {
		t.Errorf("format tag = %d, want 1", got)
	}
	if got := binary.LittleEndian.Uint16(wav[22:24]); got != 1 {
		t.Errorf("channels = %d, want 1", got)
	}
	if got := binary.LittleEndian.Uint32(wav[24:28]); got != 44100 {
		t.Errorf("rate = %d, want 44100", got)
	}
	if got := binary.LittleEndian.Uint32(wav[28:32]); got != 44100*2 {
		t.Errorf("byteRate = %d, want %d", got, 44100*2)
	}
	if got := binary.LittleEndian.Uint16(wav[32:34]); got != 2 {
		t.Errorf("blockAlign = %d, want 2", got)
	}
	if got := binary.LittleEndian.Uint16(wav[34:36]); got != 16 {
		t.Errorf("bits = %d, want 16", got)
	}
	if got := binary.LittleEndian.Uint32(wav[40:44]); got != uint32(len(wantPCM)) {
		t.Errorf("data size = %d, want %d", got, len(wantPCM))
	}
	if string(wav[44:]) != string(wantPCM) {
		t.Errorf("PCM payload mismatch")
	}

	// 空样本：合法的 44 字节 WAV。
	empty, err := EncodeWAV16(nil, 16000)
	if err != nil || len(empty) != 44 {
		t.Errorf("empty encode: len=%d err=%v, want 44/nil", len(empty), err)
	}
	// 非法采样率。
	for _, rate := range []int{0, -1} {
		if _, err := EncodeWAV16(samples, rate); err == nil {
			t.Errorf("rate %d: expected error", rate)
		}
	}
}

func TestDecodeWAV16kMonoValid(t *testing.T) {
	samples := []int16{0, 1000, -1000, 32767, -32768}
	wav := buildTestWAV(1, 1, 16000, 16, pcm16(samples...), true)
	got, err := DecodeWAV16kMono(wav)
	if err != nil {
		t.Fatalf("DecodeWAV16kMono: %v", err)
	}
	if len(got) != len(samples) {
		t.Fatalf("len = %d, want %d", len(got), len(samples))
	}
	for i, s := range samples {
		want := float32(s) / 32768.0
		if got[i] != want {
			t.Errorf("sample[%d] = %v, want %v", i, got[i], want)
		}
	}

	// 空 data：允许解析（返回空样本；handler 会按空音频/过短返回 400）。
	emptyWAV := buildTestWAV(1, 1, 16000, 16, nil, false)
	got, err = DecodeWAV16kMono(emptyWAV)
	if err != nil || len(got) != 0 {
		t.Errorf("empty data: len=%d err=%v, want 0/nil", len(got), err)
	}

	// 与 EncodeWAV16 闭环（16 kHz）：带舍入误差但应在 1/32768 内。
	in := []float32{0, 0.5, -0.5, 0.25, -0.25, 1, -1}
	enc, err := EncodeWAV16(in, 16000)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := DecodeWAV16kMono(enc)
	if err != nil {
		t.Fatalf("decode encoded: %v", err)
	}
	for i := range in {
		if math.Abs(float64(dec[i]-in[i])) > 1.0/32768.0+1e-9 {
			t.Errorf("round-trip[%d]: got %v want %v", i, dec[i], in[i])
		}
	}
}

func TestDecodeWAV16kMonoErrors(t *testing.T) {
	goodPCM := pcm16(1, 2, 3, 4)
	cases := []struct {
		name     string
		data     []byte
		contains []string
	}{
		{"not riff", []byte("not a wav file at all"), []string{"RIFF/WAVE"}},
		{"truncated", func() []byte {
			// 截断 data 块：保留 data 头（声明 8 字节）但只给 2 字节负载。
			wav := buildTestWAV(1, 1, 16000, 16, goodPCM, false)
			idx := bytes.Index(wav, []byte("data"))
			return wav[:idx+8+2]
		}(), []string{"truncated WAV chunk"}},
		{"missing fmt", func() []byte {
			// WAVE + data，但没有 fmt。
			out := make([]byte, 12)
			copy(out[0:4], "RIFF")
			copy(out[8:12], "WAVE")
			out = append(out, []byte("data")...)
			tmp := make([]byte, 4)
			binary.LittleEndian.PutUint32(tmp, 4)
			out = append(out, tmp...)
			return append(out, goodPCM[:4]...)
		}(), []string{"missing WAV fmt chunk"}},
		{"missing data", func() []byte {
			fmtChunk := make([]byte, 16)
			binary.LittleEndian.PutUint16(fmtChunk[0:2], 1)
			binary.LittleEndian.PutUint16(fmtChunk[2:4], 1)
			binary.LittleEndian.PutUint32(fmtChunk[4:8], 16000)
			binary.LittleEndian.PutUint16(fmtChunk[14:16], 16)
			out := make([]byte, 12)
			copy(out[0:4], "RIFF")
			copy(out[8:12], "WAVE")
			out = append(out, []byte("fmt ")...)
			tmp := make([]byte, 4)
			binary.LittleEndian.PutUint32(tmp, 16)
			out = append(out, tmp...)
			return append(out, fmtChunk...)
		}(), []string{"missing WAV data chunk"}},
		{"short fmt", func() []byte {
			out := make([]byte, 12, 12+8+8)
			copy(out[0:4], "RIFF")
			copy(out[8:12], "WAVE")
			out = append(out, []byte("fmt ")...)
			tmp := make([]byte, 4)
			binary.LittleEndian.PutUint32(tmp, 8)
			out = append(out, tmp...)
			out = append(out, make([]byte, 8)...)
			out = append(out, []byte("data")...)
			binary.LittleEndian.PutUint32(tmp, 2)
			out = append(out, tmp...)
			return append(out, 0, 0)
		}(), []string{"short WAV fmt chunk"}},
		{"44100 hz", buildTestWAV(1, 1, 44100, 16, goodPCM, false), []string{"44100 Hz", "16000"}},
		{"stereo", buildTestWAV(1, 2, 16000, 16, goodPCM, false), []string{"2 channels", "mono"}},
		{"8-bit", buildTestWAV(1, 1, 16000, 8, goodPCM, false), []string{"8-bit", "16-bit"}},
		{"float tag", buildTestWAV(3, 1, 16000, 16, goodPCM, false), []string{"format tag 3"}},
		{"44100 stereo combined", buildTestWAV(1, 2, 44100, 16, goodPCM, false), []string{"2 channels", "44100 Hz"}},
		{"odd data", buildTestWAV(1, 1, 16000, 16, []byte{1, 2, 3}, false), []string{"not a multiple of 2"}},
		{"data before fmt", func() []byte {
			// data 在前、fmt 在后：解析器应能同时收集（允许）。
			fmtChunk := make([]byte, 16)
			binary.LittleEndian.PutUint16(fmtChunk[0:2], 1)
			binary.LittleEndian.PutUint16(fmtChunk[2:4], 1)
			binary.LittleEndian.PutUint32(fmtChunk[4:8], 16000)
			binary.LittleEndian.PutUint16(fmtChunk[14:16], 16)
			var body []byte
			tmp := make([]byte, 4)
			body = append(body, []byte("data")...)
			binary.LittleEndian.PutUint32(tmp, 2)
			body = append(body, tmp...)
			body = append(body, 0, 0)
			body = append(body, []byte("fmt ")...)
			binary.LittleEndian.PutUint32(tmp, 16)
			body = append(body, tmp...)
			body = append(body, fmtChunk...)
			out := make([]byte, 12)
			copy(out[0:4], "RIFF")
			copy(out[8:12], "WAVE")
			return append(out, body...)
		}(), nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := DecodeWAV16kMono(tc.data)
			if tc.contains == nil {
				if err != nil {
					t.Fatalf("expected ok, got error: %v", err)
				}
				if len(got) != 1 {
					t.Fatalf("len = %d, want 1", len(got))
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error, got %v", got)
			}
			for _, sub := range tc.contains {
				if !strings.Contains(err.Error(), sub) {
					t.Errorf("error %q does not contain %q", err.Error(), sub)
				}
			}
		})
	}
}
