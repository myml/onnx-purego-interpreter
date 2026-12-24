# QA：质量/参照核对记录（2026-12-24 19:47–19:52，本机）

> 本轮只做质量/参照核对与文档记录：**未改性能代码、未改 `cmd/`、未操作 N150 生产、不 commit**。
> 本机为 4 vCPU 容器，期间宿主机有协作者 TTS 任务占用 CPU；下文耗时仅供参照，不是性能基准
> （性能见 [PERF.md](PERF.md)）。模型固定为
> `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` 的 `model.onnx`（fp32）/
> `model.int8.onnx`（int8）+ `tokens.txt`；`ITN=false`、`Language=auto`（除非注明）。
> `int8 default` = 默认构建（纯 Go 回退）；`int8 SIMD` = `GOEXPERIMENT=simd` 构建；在两者都实际运行的
> 样本（`test_wavs` 5 个、2 s、13.6 s、静音）上文本一致；42 s 仅运行 int8 SIMD 分段。

## 1. 参照核对：`开放时间` vs `开饭时间` 的结论

**已由 lead 在 N150 生产环境核实**（`/opt/tts/bin/python`，`sherpa_onnx 2.0.4`，与 Go 使用同一份
`/opt/asr-go/models/sensevoice/model.int8.onnx` + tokens）：

- `zh_2s.wav` → **`开饭时间`**；
- `zh_13_6s.wav` → 标准 66 rune 文案（`人工智能语音合成技术近年来发展迅速…`），与 Go 一致；
- 本机 Go fp32 对同一 2 s 片段 → `开饭时间`；本机 Go int8（默认/SIMD）→ `开饭时间`。

**结论**：`开放时间` vs `开饭时间` 是 **FunASR PyTorch 管线 vs sherpa-onnx ONNX 管线/导出模型**
之间的差异，不是 Go 前端（fbank/LFR/CMVN）或 int8 量化/推理的 bug。Go 与 sherpa-onnx 2.0.4
在同一 ONNX 模型上文本一致。不要据此修改 Go 前端来“修正”该差异。

## 2. 文本一致性表（本机 Go，fp32 / int8）

### 2.1 `test_wavs` 官方 5 个样本（整段，ITN=false，Language=auto）

| 音频（时长） | fp32 文本 | int8 文本（default 与 SIMD 相同） | fp32 vs int8 | 自动语言 / 情绪 / 事件 |
|---|---|---|---|---|
| `zh.wav`（5.59 s） | `开饭时间早上九点至下午五点` | `开饭时间早上九点至下午五点` | 一致 | `zh` / `NEUTRAL` / `Speech` |
| `en.wav`（7.15 s） | `the tribal chieftain called for the boy and presented him with fifty pieces of gold` | `the tribal chieftain called for the boy and presented him with fifty pieces of code` | **已知 `gold`→`code`** | `en` / `NEUTRAL` / `Speech` |
| `ja.wav`（7.20 s） | `うちの中学は弁当制で持っていきない場合は50円の学校販売のパンを買う` | 同 fp32 | 一致 | `ja` / `NEUTRAL` / `Speech` |
| `ko.wav`（4.61 s） | `조금만 생각을 하면서 살면 훨씬 편할 거야` | 同 fp32 | 一致 | `ko` / `NEUTRAL` / `Speech` |
| `yue.wav`（5.15 s） | `呢几个字都表达唔到我想讲嘅意思` | 同 fp32 | 一致 | `yue` / `NEUTRAL` / `Speech` |

- `int8 default` 与 `int8 SIMD` 在上述 5 个样本上**文本完全一致**（SIMD 只改 MatMulInteger 累加实现，
  测试与参考实现逐位一致）。
- 5 个样本均无 `<|...|>` 残留；`Language` 字段为模型检测标签（非请求 hint）。
- 本机观测峰值 RSS（仅参照）：`zh` fp32 4165 MB / int8 1680 MB；`en` 4329/1950 MB；`ja` 4332/1956 MB；
  `ko` 4068/1515 MB；`yue` 4119/1602 MB（int8 SIMD +4 MB 级）。
- 既有测试锁定：fp32 `en` 期望 `gold`、int8 `en` 期望 `code`；`zh.wav` noitn 期望
  `开饭时间早上九点至下午五点`（`TestFP32` / `TestInt8` 均通过）。

### 2.2 现有 2 s / 13.6 s / 42 s 样本

| 音频 | fp32 | int8 默认 | int8 SIMD | 备注 |
|---|---|---|---|---|
| `zh.wav` 前 2 s（`zh_2s.wav`） | `开饭时间` | `开饭时间` | `开饭时间` | lang `zh`，emotion `NEUTRAL`，event `Speech` |
| 2 s 强制 `Language=zh` | `开饭时间早` | `开饭时间` | `开饭时间` | **强制 hint 的差异仅在本机 fp32 出现**；auto 两模型均为 `开饭时间`（见 §4） |
| `n150_sample_tts_fp32.wav`（13.60 s） | 标准 66 rune 文案 | 同左 | 同左 | lang `zh`，emotion `HAPPY`，event `Speech`；VmHWM：fp32 5069 MB / int8 3145–3150 MB |
| `long_3x13s_42s.wav`（42.00 s，长音频分段） | 未跑（整段峰值 ~9.7 GB，超 N150 8 GB；按约束避免） | 未重跑 42 s | **5 段，198 rune = 3× 标准文案，逐字一致** | VAD 分段 8.83/8.74/7.07/9.15/7.93 s；VmHWM 3047232 kB（2975.8 MB）；run 5.490 s（RTF 0.131） |

- 13.6 s 标准文案（66 rune，逐字）：
  `人工智能语音合成技术近年来发展迅速已经广泛应用于智能客服车载导航和有声读物等场景本次测试用于评估在低功耗处理器上的实时合成与识别性能`
- 42 s 长音频：int8 SIMD 构建 `TestLongAudioReal`（`SENSEVOICE_LONG=1`，`SENSEVOICE_LONG_MAX_RSS_MB=3072`）
  **PASS**，文本断言与 3× 基线逐字一致；分段文本跨段边界处存在切分（每段文本本身为片段），
  聚合后为 3× 标准文案（198 rune）。**42 s 整段 / 42 s fp32 / 42 s 默认构建未重跑**。
- 13.6 s fp32 整段在本机跑通，文本与 int8 一致（66 rune）；fp32 峰值约 5.07 GB。
- 说明：本机 13.6 s / 42 s 耗时受宿主机 TTS 任务影响（如 13.6 s fp32 10.2 s、int8 SIMD 2.6 s），
  **不要当作性能结果**；性能数据见 PERF.md F/G 节的 clean 实测。

## 3. 空 / 静音 / 边界输入

| 输入 | 模型 | 结果 |
|---|---|---|
| 空 WAV（0 采样） | fp32 / int8 | 错误：`sensevoice: empty audio`（`ErrEmptyAudio`） |
| 1 采样 WAV | int8 SIMD | 错误：`sensevoice: audio too short; need at least 25 ms (400 samples at 16 kHz mono): got 1 samples, need at least 400` |
| 2 s 全零（数字静音） | fp32、int8 默认、int8 SIMD | 原始 `Recognizer.Transcribe` **不返回空文本**：返回 `그`（lang=`ko`，emotion=`EMO_UNKNOWN`，event=`Speech`）——三路一致；非崩溃/非 panic |
| 2 s 全零（长音频路径） | 已有轻量单测 | `TestLongTranscriberAllSilence` PASS：全静音**不调用识别器**，返回空文本（ITN 选项原样反映）；`TestLongTranscriberEmptyAudio` PASS：空音频保持 `ErrEmptyAudio` |

**结论**：
- 原始 `Recognizer.Transcribe` **不做 VAD**，静音段会被模型“解码”成短 token（本次为韩文 `그`/ko），
  不应把“识别结果非空”当成人声；若需要静音过滤/长音频，请使用 `LongTranscriber`（Silero VAD +
  能量回退）或调用方前置 VAD。
- 空/过短音频由 `Recognizer` 显式报错（`ErrEmptyAudio` / 最短 25 ms 校验），不会静默返回空串。
- 既有文档中“纯静音长音频返回空文本（不调用 ASR）”仅指 `LongTranscriber` 路径，原始 `Recognizer`
  不适用；README 已补充说明。

## 4. 语言 auto 行为

- 5 个官方样本 + 2 s + 13.6 s 默认 `Language=auto` 时，`Result.Language` 检测标签分别为
  `zh` / `en` / `ja` / `ko` / `yue` / `zh` / `zh`，与音频语种一致。
- `Result.Language` 是**模型检测到的标签**，不是请求的 hint；`Language` 输入是查询条件而非硬约束。
- 2 s 片段强制 `Language=zh`：本机 **fp32** 额外输出一个“早”字（`开饭时间早`）；本机
  **int8 默认/SIMD** 仍为 `开饭时间`。因此“强制 zh 多出早字”并非 int8 行为，也不应作为默认用法；
  生产建议保持 `auto`，仅在对语料回归后使用按次覆盖。
- 本次未穷举其它语种/错误 hint；错误 hint 可能导致退化，不作保证。

## 5. 已知质量差异（记录，不夸大）

1. **`gold`→`code`（en.wav，int8）**：fp32 为 `fifty pieces of gold`，int8 为 `fifty pieces of code`；
   这是既有已知 int8 量化差异，测试已锁定（`TestFP32` 期望 `gold`、`TestInt8` 期望 `code`）；
   源码与 README 原先已记录，本次复核一致。
2. 在本次实际运行了 fp32 与 int8 对照的样本（5 个 `test_wavs`、2 s、13.6 s、静音）中，
   **除 `gold`→`code` 与 2 s 强制 `zh` 的 fp32/int8 差异外，未观察到其它 fp32 vs int8 差异**；
   在 int8 default 与 SIMD 都运行过的样本上文本一致。42 s 仅运行 int8 SIMD 分段（无 fp32/默认
   构建对照，也未跑整段），不作为对照结论。
3. 样本量有限（5 个官方 wav + 3 个现有音频 + 合成静音），**不是** CER/WER 评测，不构成对所有
   语料/噪声/口音的保证；FunASR PyTorch 基线本次未重跑（`开放时间`/`开饭时间` 以 lead 的
   N150 sherpa-onnx 2.0.4 复核为准）。
4. FunASR 使用 FSMN-VAD + fbank dither=1.0，本包为整段/分段 + dither=0；真实语料仍可能有
   个别 token/空格差异（如历史记录的 ja `き/け`、ko 空格），本次样本未见额外差异。

## 6. N150 性能差距（参照，非本机优化目标）

| N150，int8，4 线程 | 2 s | 13.6 s |
|---|---:|---:|
| sherpa-onnx C++ 2.0.4（lead 实测） | 0.154 s | 0.929 s |
| 本包 Go（lead 实测，`GOEXPERIMENT=simd` 构建） | 0.979 s | 6.141 s |
| 倍率（Go / C++） | ≈6.4× | ≈6.6× |

- 剩余性能差**主要来自 MatMulInteger 内核**：Go 侧为纯 Go + `archsimd` AVX2 256-bit 的
  **uint8 4 行×16 列**内核（`Uint16` 乘 + 宽化到 `Uint32` 累加，无 VNNI 字节点积）；C++/ORT
  使用手工优化的 int8 GEMM（含 VNNI/多级缓存/寄存器分块等）。
- N150 支持 AVX-VNNI，但 Go 1.26 的 `simd/archsimd` 目前**不提供可用的 uint8×int8→int32
  VNNI/字节点积封装**（已检查其 256-bit API：只有 Uint16 乘法、饱和 `DotProductPairsSaturated`
  等，无法在 255×255 数值范围直接得到无饱和 int32 点积）；加上 Go 的寄存器/代码生成限制，
  纯 Go 约束下当前 4×16 内核已接近上限。
- 其它非 MatMulInteger 项（binaryOp、DynamicQuantizeLinear、softmax/exp、GC、fp32 attention
  GEMM 等）在 SIMD 构建 profile 中合计约 35–40% CPU，但不是 N150 与 C++ 差距的主因；
  **不再尝试重构 matmul 内核**（收益/风险比不合适，见 PERF.md G/H 节）。
- 本机与 N150 硬件不同（本机 4 vCPU Zen5 容器），不要直接比较绝对耗时；N150 的 C++/Go 数字
  均由 lead 在 N150 实测。

## 7. 复现命令（本机，仅参照）

```bash
DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
# 构建 demo（默认 / SIMD）
go build -o /tmp/qa-bin/svdemo-default ./stt/sensevoice/cmd/sensevoice-demo
GOEXPERIMENT=simd go build -o /tmp/qa-bin/svdemo-simd ./stt/sensevoice/cmd/sensevoice-demo
# 单样本
GOMEMLIMIT=6GiB /tmp/qa-bin/svdemo-default -model-dir "$DIR" -model fp32 -wav "$DIR/test_wavs/en.wav"
GOMEMLIMIT=6GiB /tmp/qa-bin/svdemo-simd    -model-dir "$DIR" -model int8 -wav "$DIR/test_wavs/en.wav"
# 2 s 片段：从 test_wavs/zh.wav 截前 32000 采样另存为 16-bit WAV 后传入 -wav
# 2 s 强制 zh：在命令中加 -language zh
# 静音：用 Python wave 写 2 s 全零 16k mono 16-bit WAV 后传入 -wav
# 42 s 长音频分段（int8 SIMD；不要跑 42 s 整段/fp32）
GOEXPERIMENT=simd SENSEVOICE_LONG=1 GOMEMLIMIT=3GiB \
  SENSEVOICE_MODEL_DIR="$DIR" SENSEVOICE_LONG_MODEL=int8 \
  SENSEVOICE_LONG_WAV=/root/n150/work/models/sensevoice/audios/long_3x13s_42s.wav \
  SENSEVOICE_LONG_MAX_RSS_MB=3072 \
  go test ./stt/sensevoice -run '^TestLongAudioReal$' -v -count=1 -timeout 3m
```

- 原始 `Recognizer.Transcribe` 不做 VAD，静音样本会输出短 token；长音频/静音过滤请走
  `LongTranscriber`（默认 VAD），或调用方前置 VAD。
- 42 s 整段（~9.7–9.8 GB）与 42 s fp32 未运行；N150 生产未操作；本轮未改性能代码、未 commit。
