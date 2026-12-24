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
- `TranscribeOptions`（按次覆盖）：
  - `Language`：空=沿用 Recognizer 默认；否则必须是 `auto/zh/en/yue/ja/ko`。
  - `ITN`：**只要传入 `TranscribeOptions` 就按字面值生效**（零值 `false` 即关闭）。
    只想覆盖 Language 时：`o := r.DefaultTranscribeOptions(); o.Language = "zh"; r.Transcribe(pcm, o)`。
  - 不传任何 `TranscribeOptions`：使用 `New` 时的默认语言与默认 ITN。
    `Transcribe(pcm, TranscribeOptions{ITN: true})` 即按次开启 ITN。
- 并发：`Recognizer` 并发安全，但内部用互斥锁**串行化** `onnx.Session.Run`（Session 非并发安全）；
  并发调用会排队。多个 worker 需各自 `New`（内存×N，不推荐在 8 GB 的 N150 上这样做）。
- 当前不支持 context 取消、最大时长、流式、batch>1；分段/超时/取消由调用方控制。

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
- **语言提示**：`language` 是查询条件而非硬约束；**默认 auto**。实测同一 2 s 片段
  `auto` 得 `开饭时间`，强制 `zh` 得 `开饭时间早`（ORT 亦如此）；强制错误语种可能退化。
  因此 API 虽支持按次覆盖，生产不建议开放非 auto 值，除非对目标语料做过回归。
- **int8**：内存更小，但质量有可观测差异：en.wav `gold` → `code`（fp32/FunASR 为 `gold`）；
  本包会如实返回模型结果（测试中明确断言 int8 的 `code`、fp32 的 `gold`）。
- **与 FunASR 其它差异**：FunASR 用 FSMN-VAD 分段 + fbank dither=1.0（随机噪声），本包/ sherpa
  为整段 + dither=0（确定性）；真实语音样本上可能偶发个别 token/空格差异（如 ja `き/け`、ko 空格），
  中文 TTS 样本逐字一致。FunASR 的 VAD/时间戳不包含在本包内。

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

## 性能/内存与 N150 限制

详见 [`PERF.md`](PERF.md)。要点（本机 4 vCPU，纯 Go 解释器默认优化）：

- fp32：2 s 约 1.6–2.3 s（RTF≈0.8–1.2）、5.6 s 约 3.7–5.6 s（RTF≈0.7–1.0）、
  13.6 s 约 14–16 s（RTF≈1.1）、**42 s 约 46 s、峰值 RSS 9.7 GB**；
  13.6 s 峰值 RSS 约 5.2 GB。
- int8：内存更低（2 s 1.1 GB、5.6 s 1.7 GB、13.6 s 3.2 GB），但**不更快**（RTF≈0.9–1.1）；
  42 s 仍约 9.8 GB（内存由 T 相关激活主导）。
- N150（4 核 E-core、8 GB）：纯 Go fp32 预计比本机慢 2–3 倍（13.6 s 音频约 30–50 s）；
  **42 s 单段会 OOM**。因此 N150 上必须：
  1. 先 VAD 切段，单段 **≤10–15 s（建议 ≤10 s）**；短语音/异步队列；单会话串行；
  2. 实时/并发场景优先使用 sherpa-onnx/ORT（C++）作为推理后端；纯 Go 用于离线/低并发/二期；
  3. 如必须纯 Go 实时，需进一步优化内核（注意力/GEMM/内存复用），并在 N150 实测 RTF 后再决策。
- 本包不含 VAD、重采样、HTTP 服务；见"集成建议"。

## 已知限制与风险

- 纯 Go 性能/内存是主要风险（见上）；`Session.Run` 串行化，单进程并发=1。
- 长音频（>15 s）不切段时质量/内存/延迟不可控；N150 8 GB 下 42 s 单段无法容纳。
- int8 精度差异（en `gold`→`code`）；默认 auto 选 fp32；int8 需按场景回归。
- 语言 hint 会影响边界解码（2 s auto/zh 差异）；建议固定 auto；`Language` 覆盖仅给高级用户。
- ITN 默认 false 以对齐现网；开启后标点/数字/英文大写变化需下游确认。
- 与 FunASR 的分段/dither/词表空格差异可能导致个别 token 不同（中文 TTS 样本已逐字对齐）。
- 仅 16 kHz 单声道；不支持流式/取消/最大时长/batch>1/时间戳精确对齐/繁简转换/emoji 映射。
- 模型版本绑定：测试/期望值针对 `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`；
  换用 2025-09-09（粤语微调）或其它模型需重新生成 testdata 与回归。
- 尚未在 N150 上实测本包（按约束未上传模型/未在 N150 运行）；本机数据仅作参考。
- 验证状态（2026-12-24）：轻量单测全部通过；模型集成测试因宿主内存压力暂停后需重跑
  （已通过子项与待办见 PERF.md 的"验证状态"）。

## 集成建议（N150）

1. **VAD 切段**：复用/替换为 silero-vad（ONNX，2.2 MB；纯 Go 可加载，需补分块/状态/阈值）
   或能量/静音 VAD；单段 ≤10–15 s，最长 30 s 兜底；短句原样；静音返回空。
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
