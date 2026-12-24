# stt/sensevoice — SenseVoice 纯 Go ONNX 推理包

`stt/sensevoice` 是 [onnx-purego-interpreter](../..) 仓库内的一个可复用、纯 Go、无 CGO 的 SenseVoice 识别包：

```
16 kHz 单声道 PCM
  → Kaldi 风格 80 维 fbank（25 ms/10 ms，Hamming，20–8000 Hz mel，log）
  → LFR(7,6) + metadata CMVN（560 维）
  → ONNX 推理（fp32 或 int8 的 SenseVoice ONNX）
  → CTC 贪心解码 → 去掉前 4 个 query field → token 表（▁→空格）→ 文本 + 语言/情绪/事件
```

不依赖 CGO、Python、SentencePiece、ffmpeg 或任何第三方 Go 库；仅使用标准库与本仓库的
`onnx` / `tensor` 包。模型/特征参考与对照结论见 `/root/n150/work/asr-analysis.md`。

## 目录

| 路径 | 内容 |
|---|---|
| `sensevoice.go` | 公开 API：`New`、`Options`、`Recognizer`、`Transcribe`、`TranscribeInt16`、`TranscribeOptions`、`Result`、错误、token 表、CTC 解码 |
| `frontend.go` | 纯 Go 声音前端：fbank、FFT、mel 滤波器组、LFR、CMVN |
| `metadata.go` | 从 ONNX 字节提取 `metadata_props`（顶层字段 14）并校验 SenseVoice 参数 |
| `internal/wav/wav.go` | 测试/示例用最小 WAV 读取器（仅 16 kHz、16-bit PCM） |
| `cmd/sensevoice-demo/` | 命令行示例（WAV → 文本 + 耗时/RTF/峰值 RSS） |
| `testdata/` | 合成音频的 KNF 参考特征、既有 `feat_*.bin` 参考、期望文本（见下） |
| `*_test.go` | 单测 + 模型集成测试 + 基准 + 性能测量（`TestPerfMetrics` 默认跳过） |

## 模型

使用 sherpa-onnx 官方 `asr-models` 的 SenseVoice 导出（与 N150 现用 `iic/SenseVoiceSmall` 对应）：

- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.onnx`（fp32，937,617,178 B）
- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx`（int8，239,233,841 B）
- `tokens.txt`（25055 行，315,894 B）

模型目录需包含 `model.onnx` 和/或 `model.int8.onnx`，以及 `tokens.txt`（可用 `Options.TokensFile`
覆盖）。默认 `Options.Model="auto"` 优先 fp32（与 FunASR 输出更接近），其次 int8。

- 模型权重许可：**FunASR Model Open Source License Agreement v1.1**（需注明来源/作者并保留模型名）；
  FunASR / SenseVoice 代码为 MIT；sherpa-onnx 为 Apache-2.0；本仓库代码为 MIT。
- 包内不附带模型权重；`testdata/` 仅有派生特征/期望文本/合成音频，不含模型。

## 快速开始

```go
package main

import (
	"fmt"
	"log"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
)

func main() {
	r, err := sensevoice.New("/opt/asr-go/models/sensevoice", sensevoice.Options{
		Model:    "auto",   // "auto" | "fp32" | "int8" | 一个 .onnx 路径
		Language: "auto",   // auto | zh | en | yue | ja | ko
		// ITN 默认 false（无标点，与当前 N150 FunASR 服务一致）
	})
	if err != nil {
		log.Fatal(err)
	}

	// pcm: 16 kHz 单声道 float32，范围约 [-1,1]；长度 >= 400 样本（25 ms）。
	// res, err := r.Transcribe(pcm)
	// 另：16-bit PCM 可直接用 r.TranscribeInt16(pcm16, ...)

	// 按次开启标点/数字 ITN（text_norm=14）：
	// res, err := r.Transcribe(pcm, sensevoice.TranscribeOptions{ITN: true})

	_ = r
}
```

命令行示例（需要 16 kHz 单声道/立体声 16-bit PCM WAV；不做重采样）：

```bash
go run ./stt/sensevoice/cmd/sensevoice-demo \
  -model-dir /root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -model int8 -wav /path/to/16k_mono.wav
```

输出包含 `text / lang / emotion / event / itn / time / rtf / peak RSS`。

## API

### `New(modelDir string, opts Options) (*Recognizer, error)`

`Options`：

| 字段 | 默认 | 说明 |
|---|---|---|
| `Model` | `""`/`"auto"` | `auto` 优先 fp32 其次 int8；`fp32`/`int8` 显式选择；`model.onnx`/`model.int8.onnx` 或 `.onnx` 路径（相对 `modelDir`）也可。 |
| `Language` | `"auto"` | 默认语种提示：`auto/zh/en/yue/ja/ko`。**建议保持 auto**（见"语言提示"）。 |
| `ITN` | `false` | 默认是否启用标点/数字 ITN（`text_norm=14` withitn；false 为 `15` woitn）。 |
| `Threads` | `0` | 0=解释器默认（GOMAXPROCS）；>0 时设置 `KernelConfig.MaxThreads`。 |
| `TokensFile` | `""` | 空= `<modelDir>/tokens.txt`。 |

加载失败时返回可用 `errors.Is` 判断的错误：`ErrModelNotFound`、`ErrUnsupportedModel`、
`ErrInvalidLanguage` 等。`New` 校验 ONNX metadata（`model_type=sense_voice_ctc`、LFR/CMVN、
语言与 ITN id、词表大小）以及模型输入恰为 `x / x_length / language / text_norm`；
Fun-ASR Nano 或其它模型会被拒绝。

### `(*Recognizer).Transcribe(pcm []float32, opts ...TranscribeOptions) (Result, error)`

- `pcm`：16 kHz 单声道 float32，归一化到约 `[-1,1]`。前端按 `normalize_samples=0` 乘 32768
  后提特征（与 sherpa-onnx 一致）；若 metadata 指定 `normalize_samples=1` 则不缩放。
  长度 < 400 样本返回 `ErrAudioTooShort`；空切片返回 `ErrEmptyAudio`；含 NaN/Inf 返回 `ErrInvalidPCM`。
- `(*Recognizer).TranscribeInt16(pcm []int16, opts ...TranscribeOptions)`：16-bit PCM 便捷入口
  （按 `/32768` 转 float32，与 float32 路径等价）。
- 长音频（可选）：`NewLongTranscriber(rec, vad.Config)` → `(*LongTranscriber).Transcribe` /
  `TranscribeInt16`，返回 `LongResult`（聚合 `Result` + 分段明细）。短音频（≤10 s）结果与直接调用
  `Transcribe` 完全一致；长音频自动分段，见下"长音频分段（stt/vad + LongTranscriber）"。
- `TranscribeOptions`（按次覆盖）：
  - `Language`：空=沿用 Recognizer 默认；否则必须是 `auto/zh/en/yue/ja/ko`。
  - `ITN`：**只要传入 `TranscribeOptions` 就按字面值生效**（零值 `false` 即关闭）。
    只想覆盖 Language 时：`o := r.DefaultTranscribeOptions(); o.Language = "zh"; r.Transcribe(pcm, o)`。
  - 不传任何 `TranscribeOptions`：使用 `New` 时的默认语言与默认 ITN。
    `Transcribe(pcm, TranscribeOptions{ITN: true})` 即按次开启 ITN。
- 并发：`Recognizer` 并发安全，但内部用互斥锁**串行化** `onnx.Session.Run`（Session 非并发安全）；
  并发调用会排队。多个 worker 需各自 `New`（内存×N，不推荐在 8 GB 的 N150 上这样做）。
- 当前不支持 context 取消、流式、batch>1；超时/取消由调用方控制。长音频分段由同包
  `LongTranscriber` + `stt/vad` 提供（见下）；`Recognizer.Transcribe` 本身仍是整段推理。

### `Result`

| 字段 | 说明 |
|---|---|
| `Text` | 识别文本：去掉前 4 个 query field；`▁`→空格；删除正文残留 `<\|...\|>` 标签；trim 首尾空白。 |
| `Language` | 模型检测到的语言标签（去掉 `<\|>\`），如 `zh`/`en`/`yue`/`ja`/`ko`；不是请求的 hint。 |
| `Emotion` | 首个情绪标签（如 `NEUTRAL`/`HAPPY`/`ANGRY`），可为空。 |
| `Event` | 首个事件标签（如 `Speech`/`Laughter`），可为空。 |
| `ITN` | 本次实际使用的 ITN 开关。 |
| `Tokens` | 正文（query field 之后）的 token 字符串序列（`▁` 已转空格；可能含被 `Text` 删除的 `<\|Laughter\|>` 等）。 |
| `Timestamps` | 与 `Tokens` 对应的 CTC 帧起始时间（秒）：`(token帧号-4)*10ms*lfr_window_shift`（SenseVoice 为 0.06 s）；粗粒度（≈60 ms），非强制对齐。 |

辅助方法：`ModelPath()`、`ModelFormat()`（`"fp32"`/`"int8"`）、`Metadata()`（ONNX metadata 副本）、
`DefaultTranscribeOptions()`。

### 长音频分段（`stt/vad` + `LongTranscriber`）

42 s 整段送入纯 Go 解释器峰值约 9.7 GB（8 GB N150 必 OOM）。本包新增可选长音频路径：

- `stt/vad`（新包）：**Silero VAD v5 纯 Go ONNX 推理 + 能量回退** 的语音活动检测/分段器。
  - 调用协议（与 sherpa-onnx `silero-vad-model.cc` RunV5 对齐）：输入 `[1,576]` = 前 64 样本
    overlap/context + 当前 512 新样本；`state` `[2,1,128]` 初始全 0、每帧用输出 `stateN` 替换；
    `sr` 为 **int64 标量** 16000；输出 `output[1,1]` 概率。**必须维护 64 样本 context**，只喂 512
    样本会得到近乎恒低的概率（已被 ORT 对照证实）。
    - 注意：ORT 也接受 `sr` shape `[1]`，但本仓库解释器对 `[1]` 与标量的 `Equal` 广播行为不同，
      会把 `sr` 当非 16k 走错分支（概率≈0）；本包用标量 `sr`，已与 ORT 1.32 CPU 逐帧一致
      （`zh.wav` 前 4 帧 golden：0.019246/0.020098/0.004632/0.004984；测试锁定）。
  - 配置 `vad.Config`/`vad.DefaultConfig()`：`MaxSegmentSeconds=10`（允许 2–15；短音频 ≤该值
    原样单段）、`VADThreshold=0.5`、`MergeGapSeconds=1.0`（≤1 s 停顿合并成同一语音岛；
    更长静音断开并跳过不送 ASR）、`PadSeconds=0.25`、`SearchWindowSeconds=2.0`（切点搜索窗 ±1 s）、
    `MinSegmentSeconds=1.0`、`EnergyRelThreshold=0.20`、`EnergyAbsFloor=0.0005`、`Disabled=false`、
    `StrictVAD=false`（VAD 加载/推理失败默认回退能量，错误见 `Info().VADError`）。
  - `vad.DiscoverModelPath(sensevoiceDir)` 自动查找 `<dir>/vad/silero_vad.onnx`、
    `<dir>/silero_vad.onnx`、`<父目录>/vad/silero_vad.onnx`、`<父目录>/silero_vad.onnx`。
    本机 VAD 在 `work/models/sensevoice/vad/silero_vad.onnx`（2.2 MB；**不在本仓库**，N150 需复制）。
  - 算法（A+B）：优先 Silero 逐帧概率；活动帧（>阈值）合并成语音岛；岛加 padding 后若超过
    `MaxSegmentSeconds`，按均衡目标长度在搜索窗内选**概率/能量最低的帧边界**切分（停顿处）；
    若 Silero 全部判静音但波形有明显能量，或 VAD 不可用/失败，则用自适应 RMS 能量阈值回退
    （`max(EnergyAbsFloor, EnergyRelThreshold*p90(rms))`）。纯静音长音频返回 0 段（不调用 ASR）。
  - 无 overlap（避免重复文本）；切点帧粒度 32 ms；不保证覆盖长静音（只识别语音岛及 padding）。
- `NewLongTranscriber(rec *Recognizer, cfg vad.Config)`：创建一次可复用（VAD 模型只加载一次）；
  `SegmentationInfo()` 返回 `vad.Info`（mode=`silero+energy`/`energy-fallback`/`disabled`、
  `VADLoaded`、`VADModelPath`、`VADError`、`MaxSegmentSeconds`）。
  `Transcribe(pcm, opts...)` / `TranscribeInt16(pcm, opts...)` 返回 `LongResult`：
  - 嵌入的 `Result`：`Text` 为各段文本智能拼接；`Tokens` 为各段 token 顺序拼接；
    `Timestamps` 为绝对时间（段起点 + 段内 CTC 时间）；`Language/Emotion/Event` 取第一个非空值；
    `ITN` 取选项/默认值；
  - `Segments []LongSegment`（`Start/End` 为原始 PCM 样本下标，`Result` 为该段结果）；
    `Segmented=true` 当且仅当实际分成多段（`len(Segments)>1`）；
  - **纯静音长音频**：不调用 ASR，返回空 `Text`、无 `Segments`（`ITN` 仍反映选项）；
  - 某段失败：整体返回带段下标/区间的错误，不静默丢段；
  - **短音频（≤ MaxSegmentSeconds，默认 10 s）或 `Disabled=true`**：`vad.Split` 返回整段
    `[0,len)`，只调用一次 `Recognizer.Transcribe`，聚合结果与直接调用完全一致（2 s 等现有行为/
    测试不变；不跑 VAD、不裁静音）。空音频仍返回 `ErrEmptyAudio`、<400 样本返回 `ErrAudioTooShort`
    （与 `Recognizer.Transcribe` 一致，不会被当作"长静音"）。
- 文本拼接规则（`joinSegmentTexts`）：每段 trim 后，中文/日文直接拼接；两侧都是"空格分词"文字
  （拉丁/西里尔/希腊/韩文等字母数字）时补一个空格；前段以 ASCII `.,!?;:` 结尾且后段为这类文字时
  补空格；其余直接拼（`9`+`点`→`9点`，`我用`+`iPhone`→`我用iPhone`）。**英文/韩文/混合边界
  的空格为启发式**；`Tokens` 不包含边界补的空格。模型上下文不跨段，切在词中/句中标点之外时
  可能出现个别字词/空格差异（本机 13.6 s/42 s 中文 TTS 样本与整段基线逐字一致）。
- 已接入：`cmd/voice-api`（`-vad` 默认 true、`-vad-model`、`-vad-max-seconds`）与
  `cmd/wyoming-bridge` go ASR（`-asr-vad` 默认 true、`-vad-model`、`-vad-max-seconds`）；
  VAD 路径为空时自动查找，找不到则能量分段并记录日志。纯 Go 服务推荐用 int8 + 默认 10 s；
  N150 若与 TTS 同机/想更稳，可用 `-vad-max-seconds=8`（本机 42 s 分段峰值约 2.98 GB，见 PERF.md）。

## 模型行为与后处理（与参考实现对齐）

- **query field**：模型输出 `[1, T+4, 25055]` 的原始 logits；前 4 个解码 token 依次是
  language / emotion / event / text_norm（如 `<|zh|> <|NEUTRAL|> <|Speech|> <|woitn|>`），
  文本从第 5 个解码 token 开始（与 sherpa-onnx `ConvertSenseVoiceResult` 一致）。
- **ITN**：`with_itn=14` → 模型直接输出标点 + 数字/英文规范化（例：`开饭时间早上9点至下午5点。`、
  `The … 50 pieces of … .`）；`without_itn=15` → 无标点、中文数字（例：`开饭时间早上九点至下午五点`）。
  **不需要额外 ITN/PUNC 模型或 FST**，只由 `text_norm` 输入选择。
  当前 N150 FunASR 服务默认 woitn（无标点）；开启 ITN 会改变下游文本，需产品确认。
- **token**：解码只需 `tokens.txt`；`▁`（U+2581）→空格；不做繁简转换、不做 emoji 映射。
- **特殊标签**：正文中的 `<|...|>` 统一删除（与 N150 FunASR 服务 `re.sub` 行为对齐）；
  首部 3 个 query 标签作为 `Language/Emotion/Event` 返回。
- **语言提示**：`language` 是查询条件而非硬约束；**默认 auto**。2026-12-24 本机复核：同一 2 s
  片段 `auto` 下 fp32 与 int8 均得 `开饭时间`；强制 `zh` 时 **fp32** 得 `开饭时间早`（此前 ORT
  复核一致），**int8（默认/SIMD）仍为 `开饭时间`**。强制错误语种可能退化；API 虽支持按次覆盖，
  生产不建议开放非 auto 值，除非对目标语料做过回归。详见 [QA.md](QA.md)。
- **int8**：内存更小，但质量有可观测差异：en.wav `gold` → `code`（fp32/FunASR 为 `gold`）；
  本包会如实返回模型结果（测试中明确断言 int8 的 `code`、fp32 的 `gold`）。2026-12-24 复核
  `test_wavs` 5 个样本：除 en 的 `gold→code` 外，zh/ja/ko/yue 的 int8 与 fp32 文本一致，int8
  默认构建与 SIMD 构建文本一致（42 s 仅运行 int8 SIMD 分段）；详见 [QA.md](QA.md)。
- **与 FunASR 其它差异**：FunASR 用 FSMN-VAD 分段 + fbank dither=1.0（随机噪声），本包前端
  为整段（长音频由 `LongTranscriber` 先切段再逐段提特征）+ dither=0（确定性）；真实语音样本上
  可能偶发个别 token/空格差异（如 ja `き/け`、ko 空格），中文 TTS 样本逐字一致。FunASR 的
  FSMN-VAD/精确时间戳不在本包内；本包另提供 Silero VAD v5 + 能量分段（见上）与近似 CTC 时间戳。

## 前端规格与验证

| 项 | 值 |
|---|---|
| 采样率/声道 | 16 kHz 单声道（不做重采样/混音） |
| 帧 | 25 ms（400 样本）窗，10 ms（160 样本）移，`snip_edges=true`，最短 25 ms |
| 预处理 | 去直流 → 预加重 0.97 → Hamming `0.54-0.46cos(2πi/(N-1))` → 512 点 FFT |
| mel | 80 bins，20–8000 Hz，Kaldi mel `1127*ln(1+f/700)`，功率谱，`log(max(e, FLT_EPSILON))` |
| LFR | m=7，n=6；`T_lfr=ceil(T/6)`；边界 clamp 到首/末帧 |
| CMVN | `(x + neg_mean) * inv_stddev`，560 维来自 ONNX metadata（与 N150 `am.mvn` 逐元素一致） |

与 kaldi-native-fbank（sherpa-onnx 2.0.4 使用）参考对比（本机测试输出）：

- 0.5 s 合成音频（`testdata/tone_*`）：fbank 最大绝对差 **2.96e-5**，LFR **2.96e-5**，
  经 CMVN 后 **4.41e-6**（注释见 `TestFrontendMatchesKNFReference`）。
- 真实 `zh.wav`（5.59 s，93 个 LFR 帧）：与既有 `zh_feat_noitn.bin`（KNF + sherpa 参数）对比
  最大绝对差 **2.47e-5**、平均 **1.20e-7**（`TestFrontendZhReference`）。
- LFR 实现与 FunASR `apply_lfr` / sherpa `ApplyLfr` 数值一致（差 0.0；见调研报告与 `TestApplyLFR`）。

## 测试

默认模型目录（可用环境变量覆盖）：

- `SENSEVOICE_MODEL_DIR` → 默认 `/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`
- `SENSEVOICE_AUDIO_DIR` → 默认 `/root/n150/work/models/sensevoice/audios`（仅 13.6 s 基准/性能测试用）

模型/音频缺失时相关测试自动 `Skip`；`-short` 会跳过全长度（zh 5.59 s、en 7.15 s、int8）推理。

```bash
cd /root/n150/onnx-purego-interpreter
export PATH=/root/n150/.venv-onnx/bin:$PATH

# 轻量单测（不加载模型、不占内存；前端/元数据/tokenizer/CTC 解码/错误处理）
go test ./stt/sensevoice -count=1 -run 'TestFrontendMatchesKNFReference|TestFrontendNormalizeSamples|TestApplyLFR|TestInputValidation|TestLanguageValidation|TestFrontendZhReference|TestParseONNXMetadataSynthetic|TestParseSenseVoiceMeta|TestLoadTokens|TestDecodeCTC|TestDecodeQueryFieldHandling|TestStripHelpers|TestResolveModelPath|TestNewErrors'

# 完整包测试（加载 fp32/int8 模型；峰值 RSS 约 4–5 GB；机器空闲时执行）
go test ./stt/sensevoice -count=1 -v

# 基准（模型缺失自动 Skip；13 s 音频较重，建议 -benchtime 1x）
go test ./stt/sensevoice -run '^$' -bench 'BenchmarkTranscribe2s' -benchtime 3x
go test ./stt/sensevoice -run '^$' -bench 'BenchmarkTranscribe13s' -benchtime 1x

# 性能/峰值 RSS 记录（默认跳过；建议 fp32/int8 分进程，见 PERF.md）
SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=fp32 go test ./stt/sensevoice -run TestPerfMetrics -v
SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=int8 go test ./stt/sensevoice -run TestPerfMetrics -v
```

`testdata/` 说明：

| 文件 | 来源/用途 |
|---|---|
| `tone_pcm.s16`、`tone_fbank.f32`、`tone_lfr.f32`、`tone_feat.f32` | 0.5 s 合成音频及其 KNF 参考 fbank/LFR/CMVN（无模型也可跑前端对比） |
| `cmvn_neg_mean.f32`、`cmvn_inv_stddev.f32` | 模型 metadata 的 560 维 CMVN（与 N150 `am.mvn` 一致），供无模型单测使用 |
| `zh_feat_noitn.bin`、`zh_feat_itn.bin`、`zh_feat_2s.bin`、`en_feat_noitn.bin` | `experiments/make_features.py` 生成的 [T,D,lang,text_norm,float32] 特征；用于直接验证解码/ITN/语言与既有参考一致 |
| `expected.json` | 期望文本/标签（zh 全文 noitn/itn、en fp32/int8、zh 2 s；含 2 s `language=zh` 边界差异说明） |

`testdata/` 为模型/公开 test_wavs 的派生测试数据，仅用于本仓库测试；模型权重许可见上。

## 质量与参照核对（QA）

完整记录见 [QA.md](QA.md)（2026-12-24 19:47–19:52，本机；本轮不改性能代码、不操作 N150）。

- **参照结论**：lead 在 N150 生产用 `sherpa_onnx 2.0.4` + 同一份 int8 模型/tokens 复核：
  `zh_2s.wav` → `开饭时间`、`zh_13_6s.wav` → 标准 66 rune；本机 Go fp32/int8 2 s 均为
  `开饭时间`。**`开放时间` vs `开饭时间` 是 FunASR PyTorch 管线 vs sherpa-onnx ONNX 管线的差异，
  不是 Go 前端或 int8 的 bug**。
- **文本一致性（本机 Go，ITN=false，auto）**：`test_wavs` 的 zh/ja/ko/yue 整段 fp32 与 int8
  文本一致；en 为已知 `gold`→`code`（int8）；2 s、13.6 s、42 s 长音频分段（42 s 仅 int8 SIMD）
  均与基线一致；int8 默认构建与 SIMD 构建在两者都运行过的样本（test_wavs 5、2 s、13.6 s、静音）
  上文本一致。2 s 强制 `zh` 的差异仅出现在 fp32（`开饭时间早`），int8 仍为 `开饭时间`。
- **空/静音**：空 WAV → `ErrEmptyAudio`；<25 ms → 显式长度错误；**原始 `Recognizer` 不做 VAD，
  2 s 数字静音会输出 `그`（ko/EMO_UNKNOWN），不是空文本**；`LongTranscriber`（Silero VAD + 能量）
  对全静音不调用 ASR、返回空文本（`TestLongTranscriberAllSilence`）。
- **N150 性能差距（lead 实测，int8，4 线程）**：sherpa-onnx C++ `0.154 s`（2 s）/`0.929 s`
  （13.6 s）vs 本包 Go `0.979 s`/`6.141 s`（约慢 6.4×/6.6×）。差距主要来自 MatMulInteger 内核
  （Go uint8 AVX2 4×16 vs C++/ORT 优化 int8 GEMM；N150 有 AVX-VNNI，但 Go 1.26 archsimd 当前无
  可用 VNNI 字节点积封装）。纯 Go 约束下已接近上限，**不再尝试重构 matmul 内核**。详见
  [PERF.md](PERF.md) H 节。

## 性能/内存与 N150 限制

详见 [`PERF.md`](PERF.md)。要点（本机 4 vCPU，纯 Go 解释器默认优化）：

- fp32：2 s 约 1.6–2.3 s（RTF≈0.8–1.2）、5.6 s 约 3.7–5.6 s（RTF≈0.7–1.0）、
  13.6 s 约 14–16 s（RTF≈1.1）、**42 s 约 46 s、峰值 RSS 9.7 GB**；
  13.6 s 峰值 RSS 约 5.2 GB。
- int8（**优化前基线**）：内存更低（2 s 1.1 GB、5.6 s 1.7 GB、13.6 s 3.2 GB），但**不更快**
  （RTF≈0.9–1.1）；42 s 仍约 9.8 GB（内存由 T 相关激活主导）。
- **int8 内核优化后（2026-12-24 18:40，见 PERF.md E 节）**：`MatMulInteger` 改为 int32 + 4 行
  共享 B + 任务组并行，`Where` 增加标量+广播快速路径；本机 `TestPerfMetrics/int8`：
  **2 s 首结果 0.636 s / 稳态 0.617 s（RTF 0.31）→ `开饭时间`**；
  **13.6 s 整段 3.578 s（RTF 0.263）**（此前 13.35–13.96 s）；峰值 RSS 与优化前持平（13.6 s
  约 3.15 GB，2 s 约 1.08 GB/多轮累计 1.37–1.46 GB）；文本与旧 int8 逐字一致。长音频分段
  13.6 s：3.703 s（RTF 0.272）/ 2.68 GB，文本一致；42 s 未重测（避免 42 s 重任务）。
- **ASR 第二批优化（2026-12-24 19:05，见 PERF.md F 节）**：
  - **uint8 AVX2 256-bit SIMD**（`GOEXPERIMENT=simd` 构建生效；默认构建纯 Go 回退）+
    纯 Go 小 M（2 s）列切块。本机 `TestPerfMetrics/int8`（clean）：
    - **SIMD 构建：2 s 首结果 0.354 s / 稳态 0.364 s（RTF 0.18）→ `开饭时间`；
      13.6 s 整段 1.911 s（RTF 0.140）**；默认构建：0.605/0.612 s、13.6 s 3.437 s（RTF 0.253）。
    - 相对默认纯 Go：2 s ≈1.7×、13.6 s ≈1.8×；相对 18:40 基线 13.6 s ≈1.87×；文本逐字一致。
    - 峰值 RSS **持平**（SIMD after_13s 3,227,404 kB vs 基线 3,224,976 kB，+0.07% 噪声；2 s
      与 default 相当/略低；打包缓冲用 `sync.Pool` 复用，正常层 ≤1 MB；`ctc_lo` 12.8 MB 跳过
      打包走纯 Go）；长音频分段 13.6 s：SIMD **2.073 s（RTF 0.152）/ 2.68 GB**，默认 3.726 s
      / 2.63 GB，文本一致；42 s 未重测。
  - **N150 部署注意**：int8 SIMD 只在 `GOEXPERIMENT=simd` 二进制生效（N150 支持 AVX2）；默认
    二进制只能获得小 M 列切块的少量 2 s 收益。需用 `GOEXPERIMENT=simd` 重新构建/部署 simd
    二进制并复测（上一版 N150 预览 2 s 1.399 s、13.6 s 8.836 s、42 s 28.665 s；本机 SIMD 相对
    默认约 1.7–1.9×，N150 预计同向受益，但**未实测**）。int8(signed) SIMD 未实现（模型 A/B
    为 uint8）；纯 Go 真寄存器分块/8 行草稿 microbench 更慢，未采用。
- **ASR 收尾优化（2026-12-24 19:33，见 PERF.md G 节）**：
  - `ctc_lo`（B=12.8 MB）改为**按列块流水打包**（每块 ≤512 KB，复用 pool；不分配 12.8 MB，
    HWM 不增；末尾 15 列纯 Go 补齐）；尾部 1/2/3 行改用 1 行 SIMD 内核；普通层整块打包上限
    降为 1 MB。`binaryOp`/`Cast` 分配优化未改（可选、收益有限）。
  - 干净快照 `TestPerfMetrics/int8`（`GOMEMLIMIT=3GiB`，clean）：
    - **SIMD：2 s 0.319/0.336 s（RTF 0.160/0.168）、13.6 s 1.679 s（RTF 0.123）**；
      相对 phase 6 SIMD（0.354/0.364 s、1.911 s）再降约 8–12%；相对 phase 5 基线 13.6 s 约 2.1×。
    - 默认：2 s 0.604/0.636 s、13.6 s 3.616 s（纯 Go 无变化，噪声内）。
    - VmHWM：SIMD after_13s **3,225,300 kB（<3.23 GB，且 ≤phase6 3,227,404 kB）**；
      after_2s 1,400,900 kB；after_load 967,196 kB；长音频分段 13.6 s：SIMD **1.825 s
      （RTF 0.134）/ 2687.0 MB**，默认 3.675 s / 2656.4 MB；文本逐字一致；42 s 未重测。
  - 测试：共享工作树（含协作者 WIP）默认/SIMD 全量 `stt/sensevoice`、`stt/vad`、`internal/ops`
    均 PASS（默认 46.457/1.470/0.639 s；SIMD 12.251/1.075/1.133 s，`GOMEMLIMIT=6GiB`）；
    干净快照默认/SIMD 全量、targeted `-race` 均 PASS。
  - N150：此前预览 2 s 1.068 s、13.6 s 6.757 s、42 s 21.103 s；**最新 lead 实测（int8 4 线程）**：
    Go 2 s **0.979 s**、13.6 s **6.141 s**；sherpa-onnx C++ 2 s 0.154 s、13.6 s 0.929 s（约慢
    6.4×/6.6×）。差距主要来自 MatMulInteger 内核（AVX2 4×16 vs C++/ORT；N150 有 AVX-VNNI 但 Go
    archsimd 当前不可用），纯 Go 约束下已接近上限，不再重构内核；详见 QA.md / PERF.md H 节。
    未操作 N150。
- **长音频分段（本机 int8，`GOMEMLIMIT=3GiB`；2026-12-24 18:10–18:15 实测，优化前）**：
  - 13.6 s → 2 段（7.68 s + 5.92 s）：**13.96 s / 峰值 RSS 2.68 GB**（整段 int8 为 12.97 s / 3.23 GB）；
    文本与整段基线一致。
  - 42 s → 5 段（8.83/8.74/7.07/9.15/7.93 s）：**40.87 s（RTF 0.97）/ 峰值 RSS 2.98 GB**；
    整段 int8 为 47.92 s / **9.78 GB**，整段 fp32 为 46.08 s / 9.70 GB；文本与整段基线 3× 文案
    逐字一致（见 PERF.md）。
  - VAD 本身开销很小（本机 2.2 MB 模型、约 10–30 MB 堆；`zh.wav` 5.59 s 约 0.11 s、13.6 s 约
    0.25 s，42 s 约 0.7 s 量级）。
  - **N150 结论更新**：不再要求上游必须先切段；服务内默认长音频分段（≤10 s）。N150 上仍必须：
    1. 用 **int8** + 默认 10 s（与 TTS 同机或想留更多余量可 `-vad-max-seconds=8`）；单请求串行；
    2. 复制 `silero_vad.onnx`（2.2 MB）与模型到 N150；若只放 SenseVoice 模型而无 VAD，分段
       自动回退能量（仍可用，但静音/噪声场景不如 Silero 稳）；
    3. 不要用 `-vad=false` 跑 42 s 整段（~9.7–9.8 GB 必 OOM）；fp32 长音频分段未实测，不建议；
    4. 实时/并发场景仍优先 sherpa-onnx/ORT（C++）；纯 Go 适合离线/低并发/二期；需在 N150 实测
       RTF 后决策。
- 本包现在**包含** Silero VAD v5 + 能量分段（`stt/vad` 与 `LongTranscriber`）；仍不含重采样、
  HTTP 服务；见"集成建议"。

## 已知限制与风险

- 纯 Go 性能/内存是主要风险（见上）；`Session.Run` 串行化，单进程并发=1。
- 长音频：用 `LongTranscriber` 默认分段后 42 s 峰值约 3 GB（int8）；但若调用方继续用
  `Recognizer.Transcribe` 整段、或 `vad.Config.Disabled=true` / 服务 `-vad=false`，42 s 整段仍
  ~9.7–9.8 GB（N150 8 GB 必 OOM），本包不会自动拦截。
- 分段识别：模型上下文不跨段，切点粒度为 32 ms；边界处可能有个别字词/标点/空格差异；无 overlap
  （不产生重复文本，但也没有重叠上下文）；文本拼接空格为启发式；Tokens 不含边界补的空格；
  纯静音长音频返回空文本（不调用 ASR，**仅 `LongTranscriber` VAD/能量路径**）；`Segments` 只含
  语音岛+padding，不覆盖长静音。**原始 `Recognizer.Transcribe` 不做 VAD，数字静音会输出短 token**
  （本次 2 s 静音为 `그`/ko/`EMO_UNKNOWN`）；静音过滤请用 `LongTranscriber` 或调用方前置 VAD。
- Silero VAD：仅验证 16 kHz v5（`input/state/sr`）；模型文件不在本仓库；`sr` 必须用标量调用
  （见上）；VAD 对纯音/异常音频可能判非语音，此时若非静音会回退能量分段；极端低信噪比/远场
  可能漏检，可调 `VADThreshold`/`EnergyRelThreshold` 或 `Disabled=true`（整段）兜底。
- int8 精度差异（en `gold`→`code`）；本次 5 个官方样本其余语种与 fp32 一致（小样本，非全面保证）；
  默认 auto 选 fp32；int8 需按场景回归（见 [QA.md](QA.md)）。
- 语言 hint 会影响边界解码（2 s `zh`：fp32 `开饭时间早`，int8 仍 `开饭时间`；auto 两者均
  `开饭时间`）；建议固定 auto；`Language` 覆盖仅给高级用户。
- ITN 默认 false 以对齐现网；开启后标点/数字/英文大写变化需下游确认。
- 与 FunASR 的分段/dither/词表空格差异可能导致个别 token 不同（中文 TTS 样本已逐字对齐）。
- 仅 16 kHz 单声道；不支持流式/取消/最大时长/batch>1/时间戳精确对齐/繁简转换/emoji 映射。
- 模型版本绑定：测试/期望值针对 `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`；
  换用 2025-09-09（粤语微调）或其它模型需重新生成 testdata 与回归。
- N150 已有 lead 的预览/生产参照与 C++/Go 对比实测（见 [QA.md](QA.md)、PERF.md H 节）；本机数据
  仅作参考，N150 生产操作由 lead 统一负责。
- 验证状态（2026-12-24 19:05 更新）：
  - 默认构建：`go test ./stt/sensevoice -count=1` PASS（32.256 s，含 TestFP32/TestInt8 全量/
    TestAutoSelection/metadata）；`internal/ops` 全量 PASS（0.398 s）；`stt/vad` 全量 PASS
    （1.059 s）；`go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'` PASS；
    `go build ./...`、`go vet`、`gofmt` 通过。
  - **GOEXPERIMENT=simd 构建**：`go test ./stt/sensevoice -count=1` PASS（12.783 s）；`internal/ops`
    全量 PASS（0.928 s）；`stt/vad` 全量 PASS（1.342 s）；targeted `-race` PASS；build/vet 通过。
  - `TestPerfMetrics/int8`（clean，GOMEMLIMIT=3GiB）：默认 2 s 0.605/0.612 s、13.6 s 3.437 s；
    SIMD 2 s 0.354/0.364 s、13.6 s 1.911 s；文本 `开饭时间` / 66 rune 一致；VmHWM 见 PERF F 节
    （SIMD 与基线持平，+≤2.4 MB 噪声）。
  - 长音频分段 13.6 s：默认 3.726 s / 2628.4 MB，SIMD 2.073 s / 2681.2 MB，文本一致；
    `voice-api`/`wyoming-bridge` 2 s 烟测默认/SIMD 均 PASS（`开饭时间`，1.09 GB）。
  - **收尾优化（19:33）**：`ctc_lo` 列块流水打包（≤512 KB 缓冲）+ 尾部 1 行 SIMD；干净快照
    默认/SIMD 全量测试、targeted `-race` 均 PASS；共享工作树（含协作者 WIP）默认/SIMD 全量
    `stt/sensevoice`/`stt/vad`/`internal/ops` 亦 PASS（`GOMEMLIMIT=6GiB`）。clean SIMD
    `TestPerfMetrics/int8`：2 s 0.319/0.336 s、13.6 s 1.679 s；VmHWM after_13s 3,225,300 kB
    （<3.23 GB）；长音频分段 1.825 s / 2687.0 MB；文本 `开饭时间`/66 rune 一致。42 s 未重测。
  - **QA/参照核对（19:47–19:52）**：见 [QA.md](QA.md) 与 PERF.md H 节；本轮只做文档/质量核对，
    未改性能代码、未改 `cmd/`、未操作 N150、未 commit。
  - 此前（18:15/18:45/19:05）的 VAD、长音频 13.6 s/42 s 分段、int8 内核验证保留；42 s 本次
    未重测；fp32 `TestPerfMetrics`/benchmark 仍未跑。详见 PERF.md G 节与验证追加。

## 集成建议（N150）

1. **VAD 切段**：已提供 `stt/vad`（Silero VAD v5 纯 Go + 能量回退）与 `LongTranscriber`；
   `voice-api`/`wyoming-bridge` 已接入（默认长音频分段，单段 ≤10 s）；N150 复制
   `silero_vad.onnx`（2.2 MB）到模型目录的 `vad/` 或父目录 `vad/` 即可自动发现，缺模型时回退能量。
   短音频（≤10 s）原样单段，不改变旧行为；上游无需再强制切段，但超长静音会被跳过。
2. **输入**：HA 直接传 PCM（16 kHz、mono、s16le/float32→int16 转换）；Web 端改用浏览器
   PCM 录制/上传，或保留 ffmpeg 仅做 WebM→16k mono PCM 网关转码（非纯 Go 依赖）。
3. **队列与并发**：单 Recognizer + 串行队列（并发 1）；超时/队列上限/降级；指标记录 RTF/RSS。
4. **API**：OpenAI 兼容 `/v1/audio/transcriptions`（`file/model/language/response_format`），
   `language` 默认 auto；`use_itn`/`itn` 显式参数（默认与现网对齐 false 或按产品决策）；
   返回 `text/language`，可选 `emotion/event`；不要把 `<|...|>` 泄漏到正文。
5. **部署**：模型目录（如 `/opt/asr-go/models/sensevoice/{model.onnx|model.int8.onnx,tokens.txt}`）
   从本机 `work/models/sensevoice/` 复制（本次未上传 N150）；保留 LICENSE/归属说明与哈希；
   保留 FunASR 或 sherpa-onnx 服务做 A/B 与回滚。
6. **验收**：金标集（5 语种 test_wavs、N150 13.6 s、base_origtext 9.36 s、42 s 长音频、
   数字/专名/噪声/短句）；CER/WER 相对 FunASR（fp32 不劣化）；ITN/语言/空格/繁简策略回归；
   延迟 P95、峰值 RSS（≤ ~3–5 GB 预算）、并发 1 长稳、OOM/坏输入/超时；先灰度再切换。
7. **备选（推荐先做）**：生产推理用 sherpa-onnx 2.0.4（N150 `/opt/tts` 已有）或 ORT，
   纯 Go 用于离线/低并发；待纯 Go 优化或硬件更宽裕时再替换。

## 许可

- 本目录新增代码遵循仓库 MIT LICENSE；模型权重遵循 FunASR Model Open Source License Agreement v1.1，
  使用/分发时须注明来源与作者并保留模型名称（iic/SenseVoiceSmall / FunAudioLLM SenseVoice）。
- `testdata/` 特征与期望文本为模型输出/公开 test_wavs 的派生数据，仅用于测试。
