package vad

import (
	"math"
	"testing"
)

func sineSamples(n int, amp, freq float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(amp * math.Sin(2*math.Pi*freq*float64(i)/SampleRate))
	}
	return out
}

// TestStreamEnergySegments 用能量回退验证在线 VAD 的静音边界分段和 Flush。
func TestStreamEnergySegments(t *testing.T) {
	cfg := DefaultConfig()
	cfg.VADModelPath = ""
	cfg.MaxSegmentSeconds = 4
	cfg.MergeGapSeconds = 0.3
	cfg.MinSegmentSeconds = 0.5
	s, err := NewStream(cfg)
	if err != nil {
		t.Fatal(err)
	}
	// 0.2s 静音 + 1s 440Hz + 0.5s 静音 + 1s 440Hz + 0.5s 静音
	silence := func(sec float64) []float32 { return make([]float32, int(sec*SampleRate)) }
	wave := append([]float32{}, silence(0.2)...)
	wave = append(wave, sineSamples(SampleRate, 0.1, 440)...)
	wave = append(wave, silence(0.5)...)
	wave = append(wave, sineSamples(SampleRate, 0.1, 440)...)
	wave = append(wave, silence(0.5)...)
	var segs []Segment
	for i := 0; i < len(wave); i += 1000 {
		j := i + 1000
		if j > len(wave) {
			j = len(wave)
		}
		got, err := s.Process(wave[i:j])
		if err != nil {
			t.Fatal(err)
		}
		segs = append(segs, got...)
	}
	tail, err := s.Flush()
	if err != nil {
		t.Fatal(err)
	}
	segs = append(segs, tail...)
	if len(segs) != 2 {
		t.Fatalf("segments = %v, want 2", segs)
	}
	if segs[0].Start < 0 || segs[0].End > len(wave) || segs[1].Start < segs[0].End || segs[1].End > len(wave) {
		t.Fatalf("invalid segments %v for len=%d", segs, len(wave))
	}
	for i, seg := range segs {
		if seg.DurationSeconds() < 0.8 || seg.DurationSeconds() > 4.1 {
			t.Fatalf("segment %d duration = %.2f", i, seg.DurationSeconds())
		}
	}
}

// TestStreamSilenceNoSegment 验证纯静音不会产生段。
func TestStreamSilenceNoSegment(t *testing.T) {
	cfg := DefaultConfig()
	cfg.VADModelPath = ""
	cfg.MergeGapSeconds = 0.1
	s, err := NewStream(cfg)
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Process(make([]float32, SampleRate))
	if err != nil {
		t.Fatal(err)
	}
	tail, err := s.Flush()
	if err != nil {
		t.Fatal(err)
	}
	if len(got)+len(tail) != 0 {
		t.Fatalf("silence produced segments: %v %v", got, tail)
	}
}
