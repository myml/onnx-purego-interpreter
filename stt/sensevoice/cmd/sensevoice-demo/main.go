// sensevoice-demo 是 stt/sensevoice 的最小命令行示例：
// 读取 16 kHz 单声道 16-bit PCM WAV，调用纯 Go SenseVoice 识别并打印耗时/RTF/峰值 RSS。
//
// 用法：
//
//	go run ./stt/sensevoice/cmd/sensevoice-demo \
//	  -model-dir /root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
//	  -model int8 -wav /path/to/16k_mono.wav
//
// 注意：本工具不做重采样；WAV 必须是 16 kHz、单声道/立体声、16-bit PCM。
package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice/internal/wav"
)

func main() {
	modelDir := flag.String("model-dir", os.Getenv("SENSEVOICE_MODEL_DIR"), "包含 model.onnx / model.int8.onnx / tokens.txt 的目录（默认 $SENSEVOICE_MODEL_DIR）")
	model := flag.String("model", "auto", "模型格式：auto | fp32 | int8 | .onnx 路径")
	language := flag.String("language", "", "语种提示：空=使用默认(auto)；auto|zh|en|yue|ja|ko")
	itn := flag.Bool("itn", false, "启用标点/数字 ITN（text_norm=14）")
	threads := flag.Int("threads", 0, "解释器并行线程上限（0=默认 GOMAXPROCS）")
	wavPath := flag.String("wav", "", "16 kHz 单声道/立体声 16-bit PCM WAV 文件")
	flag.Parse()

	if *wavPath == "" {
		fmt.Fprintln(os.Stderr, "sensevoice-demo: -wav is required")
		flag.Usage()
		os.Exit(2)
	}
	if *modelDir == "" {
		fmt.Fprintln(os.Stderr, "sensevoice-demo: -model-dir or SENSEVOICE_MODEL_DIR is required")
		flag.Usage()
		os.Exit(2)
	}

	pcm, err := wav.Read(*wavPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "sensevoice-demo: read wav: %v\n", err)
		os.Exit(1)
	}

	tLoad := time.Now()
	r, err := sensevoice.New(*modelDir, sensevoice.Options{
		Model:    *model,
		Language: *language,
		ITN:      *itn,
		Threads:  *threads,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "sensevoice-demo: load: %v\n", err)
		os.Exit(1)
	}
	loadDur := time.Since(tLoad)

	var opts []sensevoice.TranscribeOptions
	if *language != "" || *itn {
		opts = append(opts, sensevoice.TranscribeOptions{Language: *language, ITN: *itn})
	}
	tRun := time.Now()
	res, err := r.Transcribe(pcm, opts...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "sensevoice-demo: transcribe: %v\n", err)
		os.Exit(1)
	}
	runDur := time.Since(tRun)
	durSec := float64(len(pcm)) / sensevoice.SampleRate

	fmt.Printf("model: %s (%s)\n", r.ModelFormat(), r.ModelPath())
	fmt.Printf("load:  %.3fs\n", loadDur.Seconds())
	fmt.Printf("audio: %s (%.2fs, %d samples)\n", *wavPath, durSec, len(pcm))
	fmt.Printf("text:  %s\n", res.Text)
	fmt.Printf("lang:  %s   emotion: %s   event: %s   itn: %v\n", res.Language, res.Emotion, res.Event, res.ITN)
	fmt.Printf("time:  %.3fs  rtf: %.3f\n", runDur.Seconds(), runDur.Seconds()/durSec)
	if hwm := procStatusKB("VmHWM"); hwm > 0 {
		fmt.Printf("peak RSS (VmHWM): %.1f MB\n", float64(hwm)/1024.0)
	}
}

// procStatusKB 读取 /proc/self/status 的数值字段（kB）；非 Linux 或读取失败返回 -1。
func procStatusKB(key string) int {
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
