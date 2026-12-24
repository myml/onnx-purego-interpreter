package sensevoice

import (
	"bufio"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// readProcStatusKB 从 /proc/self/status 读取指定字段（kB）。仅 Linux 有效；读取失败返回 -1。
func readProcStatusKB(t testing.TB, key string) int {
	t.Helper()
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return -1
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, key+":") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if v, err := strconv.Atoi(fields[1]); err == nil {
					return v
				}
			}
		}
	}
	return -1
}

// TestPerfMetrics 记录 2 s 与 13.6 s 音频的加载耗时、首结果延迟、稳态 RTF 与峰值 RSS（VmHWM）。
//
// 默认跳过；手动运行（结果见 PERF.md）：
//
//	SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=fp32 go test ./stt/sensevoice -run TestPerfMetrics -v
//	SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=int8 go test ./stt/sensevoice -run TestPerfMetrics -v
//
// 建议分别用 fp32 / int8 独立进程运行，这样 VmHWM 只反映该模型；同一进程跑两个模型时
// VmHWM 是累计峰值。13.6 s 音频需要 SENSEVOICE_AUDIO_DIR 下有 n150_sample_tts_fp32.wav。
func TestPerfMetrics(t *testing.T) {
	if os.Getenv("SENSEVOICE_PERF") == "" {
		t.Skip("set SENSEVOICE_PERF=1 to run performance measurements (see PERF.md)")
	}
	models := []string{"fp32", "int8"}
	if v := strings.TrimSpace(os.Getenv("SENSEVOICE_PERF_MODEL")); v != "" {
		models = []string{v}
	}

	zhDir := modelFileDir(t, "test_wavs/zh.wav")
	zhPCM, _ := readWAV(t, filepath.Join(zhDir, "test_wavs", "zh.wav"))
	const samples2s = 32000
	if len(zhPCM) < samples2s {
		t.Fatalf("zh.wav has %d samples, need >= %d", len(zhPCM), samples2s)
	}
	pcm2 := zhPCM[:samples2s]
	audio13 := audioFile(t, "n150_sample_tts_fp32.wav")
	pcm13, _ := readWAV(t, audio13)
	if len(pcm13) == 0 {
		t.Fatalf("empty 13s audio")
	}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			dir := modelFileDir(t, modelFileFor(model))

			hwmBefore := readProcStatusKB(t, "VmHWM")
			t0 := time.Now()
			r, err := New(dir, Options{Model: model, Language: "auto"})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			loadDur := time.Since(t0)
			hwmAfterLoad := readProcStatusKB(t, "VmHWM")
			rssAfterLoad := readProcStatusKB(t, "VmRSS")

			// 首个结果（冷启动后的第一次 Transcribe）与后续稳态结果。
			t1 := time.Now()
			resFirst, err := r.Transcribe(pcm2)
			if err != nil {
				t.Fatalf("Transcribe first: %v", err)
			}
			firstDur := time.Since(t1)
			t2 := time.Now()
			resSecond, err := r.Transcribe(pcm2)
			if err != nil {
				t.Fatalf("Transcribe second: %v", err)
			}
			secondDur := time.Since(t2)
			hwmAfter2s := readProcStatusKB(t, "VmHWM")
			if resFirst.Text != resSecond.Text {
				t.Errorf("nondeterministic text: %q vs %q", resFirst.Text, resSecond.Text)
			}

			audio13Dur := float64(len(pcm13)) / SampleRate
			t3 := time.Now()
			res13, err := r.Transcribe(pcm13)
			if err != nil {
				t.Fatalf("Transcribe 13s: %v", err)
			}
			dur13 := time.Since(t3)
			hwmAfter13s := readProcStatusKB(t, "VmHWM")
			rssAfter13s := readProcStatusKB(t, "VmRSS")

			if res13.Text == "" {
				t.Errorf("empty text for 13s audio")
			}
			t.Logf("model=%s load=%.3fs", model, loadDur.Seconds())
			t.Logf("2s audio: first=%.3fs second=%.3fs rtf(first)=%.3f rtf(second)=%.3f text=%q",
				firstDur.Seconds(), secondDur.Seconds(), firstDur.Seconds()/2.0, secondDur.Seconds()/2.0, resSecond.Text)
			t.Logf("13.6s audio: %.3fs rtf=%.3f (audio=%.2fs) text_len=%d",
				dur13.Seconds(), dur13.Seconds()/audio13Dur, audio13Dur, len([]rune(res13.Text)))
			t.Logf("VmHWM(kB): before=%d after_load=%d after_2s=%d after_13s=%d ; VmRSS(kB): after_load=%d after_13s=%d",
				hwmBefore, hwmAfterLoad, hwmAfter2s, hwmAfter13s, rssAfterLoad, rssAfter13s)
		})
	}
}
