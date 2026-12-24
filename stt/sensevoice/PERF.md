# stt/sensevoice 性能与内存记录

测量对象：本仓库 `stt/sensevoice` 包（纯 Go 前端 + onnx-purego-interpreter + CTC 解码）。
模型：`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（fp32 `model.onnx` / int8 `model.int8.onnx`）。
所有成绩均为**本机**数据，**尚未在 N150 上实测**（按约束未上传模型/未在 N150 运行本包）。

## 测试环境

- 本机容器：cgroup 4 vCPU（宿主 AMD Ryzen AI Max+ 395，16 核/32 线程），内存 10–16 GiB（调研期间
  容器内存上限有调整，测试时可能与其他任务并行）；Linux amd64；Go 1.26.8。
- 解释器：`onnx-purego-interpreter` 工作树（`MatMulInteger` / uint8 标量物化由协作者补丁提供；
  部分测试时该工作树仍在变动；默认优化开启，线程数=GOMAXPROCS(4)）。
- 音频：`zh.wav`（5.59 s）、`en.wav`（7.15 s）来自模型包 `test_wavs/`；
  `n150_sample_tts_fp32.wav`（13.60 s，`SENSEVOICE_AUDIO_DIR` 默认目录）；
  `long_3x13s_42s.wav`（42.0 s，3×13.6 s + 静音，仅调研阶段使用）；
  2 s 片段为 `zh.wav` 前 32000 个样本。
- RTF = 推理墙钟时间 / 音频时长；峰值 RSS = `/proc/self/status` 的 `VmHWM`（含模型加载、前端、
  推理张量）；「首结果」= 加载完成后第一次 `Transcribe`，「稳态」= 第二次及以后。

## A. 调研阶段独立硬件实验（非包内，`work/models/sensevoice/gotest`）

单进程、串行、仅一次 `Transcribe`（无竞争）。用于评估纯 Go 解释器的规模上限。

| 音频时长 | T(LFR) | 模型 | Run 时间 | RTF | 峰值 RSS |
|---:|---:|---|---:|---:|---:|
| 2.0 s | 33 | fp32 | 1.59 s | 0.80 | 3.90 GB |
| 2.0 s | 33 | int8 | 1.89 s | 0.95 | 1.10 GB |
| 5.59 s | 93 | fp32 | 3.67 s | 0.66 | 4.27 GB |
| 5.59 s | 93 | int8 | 5.05 s | 0.90 | 1.73 GB |
| 7.15 s | 119 | fp32 | 6.22 s | 0.87 | — |
| 7.15 s | 119 | int8 | 6.45 s | 0.90 | 2.00 GB |
| 13.60 s | 227 | fp32 | 14.43–16.49 s | 1.06–1.21 | 5.19 GB |
| 13.60 s | 227 | int8 | 12.97 s | 0.95 | 3.23 GB |
| 42.0 s | 700 | fp32 | 46.08 s | 1.10 | **9.70 GB** |
| 42.0 s | 700 | int8 | 47.92 s | 1.14 | **9.78 GB** |

模型加载（`os.ReadFile` + metadata + `NewSession`）：fp32 ≈ 0.9–1.2 s（含 GC），int8 ≈ 0.17–0.35 s。
结论：int8 只降低模型权重/部分激活内存（≤14 s 时省约 2–3 GB），**并不更快**（MatMulInteger 内核
尚未针对 int8 优化，而 fp32 有 tiled GEMM）；42 s 内存由 T 相关激活主导（~9.7 GB），
超过 N150 的 8 GB，**必须切段**。

## B. 包内集成测试观测（2026-12-24 17:27–17:31，部分完成）

当时宿主存在其它任务负载，耗时可能偏高（例如同一 zh.wav 此前独立实验 3.67 s，此处 5.63 s）。
真实全量复测应以 `-count=1` 在机器空闲时重新运行。

| 测试 | 结果 | 观测时间 |
|---|---|---:|
| `TestModelMetadataAndFormat/fp32`（加载 + metadata 校验） | PASS | 1.12 s |
| `TestModelMetadataAndFormat/int8` | PASS | 0.35 s |
| `TestFP32/zh-audio-noitn`（5.59 s 音频 → 文本"开饭时间早上九点至下午五点"） | PASS | 5.63 s（RTF≈1.01） |
| `TestFP32/zh-audio-itn`（ITN → "开饭时间早上9点至下午5点。"） | PASS | 5.58 s |
| `TestFP32/en-feature-bin`（预计算特征 → "…fifty pieces of gold"） | PASS | 6.36 s（RTF≈0.89） |
| `TestFP32/zh-2s-feature-bin`（预计算 2 s 特征 → "开饭时间"） | PASS | 2.32 s（RTF≈1.16） |
| `TestFP32/concurrency-serialized`（2 goroutine 并发调用，内部串行） | PASS | 4.19 s（合计；约 2.1 s/次） |
| `TestFP32/int16-2s-language-override`（旧版本：传了 `Language="zh"` 却期望 auto 文本） | FAIL（已修正测试） | 2.14 s |

- 旧 `int16-2s-language-override` 失败原因不是实现 bug：显式传 `Language="zh"` 时模型在 2 s 截断边界
  输出 `开饭时间早`，而 auto 输出 `开饭时间`；用 ORT 直接对同一特征验证（lang=0 → `开饭时间`，
  lang=3 → `开饭时间早`）一致。已拆为：
  - `int16-2s`（默认 auto，期望 `开饭时间`）；
  - `language-override-zh`（按次 `Language:"zh"`，期望 `开饭时间早`，写入 `testdata/expected.json`）。
- `TestInt8/*`（en `gold→code`、zh ITN 特征、默认 ITN 可配置）在本次中断前未跑完；这些用例已写好，
  结果预期与调研阶段独立实验一致（int8 en → `code`；int8 2 s ITN → `开饭时间。`；int8 zh 全文 ITN →
  `开饭时间早上9点至下午5点。`）。需在内存空闲后重跑确认。
- `TestPerfMetrics`（首结果/稳态/RTF/VmHWM 自动记录）已实现但**尚未在包内执行**；命令见下。
  首结果延迟的参考：上表各音频的第一次 `Transcribe` 即冷启动后的首结果（例如 zh 5.59 s → 5.63 s）；
  稳态与首结果的差异需由 `TestPerfMetrics` 在同进程内对比（预计首结果多出一次性内存分配/编译缓存，
  差异远小于模型加载 0.9–1.2 s）。

## B2. 长音频分段实测（2026-12-24 18:10–18:15，int8 + Silero VAD，串行独立进程）

环境：本机 16 GiB、空闲（运行前可用内存 12–15 GiB，无其它重任务/无 SIMD 并行）；
`GOMEMLIMIT=3GiB`；模型 int8；VAD 为 `work/models/sensevoice/vad/silero_vad.onnx`（2.2 MB，纯 Go）；
默认分段配置（Max=10 s、merge gap=1.0 s、pad=0.25 s、search window=2.0 s、VAD threshold=0.5）；
**没有运行 fp32 42 s 整段**（此前 int8/fp32 整段 42 s 数据见 A 表，仅作对照）。

| 场景 | 分段数/段长（s） | 模型 | 识别耗时 | RTF | 峰值 RSS（VmHWM） | 文本 vs 整段基线 |
|---|---|---:|---:|---:|---:|---|
| 13.6 s `n150_sample_tts_fp32.wav`（`stt/sensevoice` `TestLongAudioReal`） | 2：7.68 + 5.92 | int8 | 13.96 s | 1.03 | **2677.7 MB** | 1× 标准文案，逐字一致 |
| 42 s `long_3x13s_42s.wav`（`TestLongAudioReal`） | 5：8.83/8.74/7.07/9.15/7.93 | int8 | 40.87 s | 0.97 | **2976.4 MB** | 3× 标准文案，逐字一致 |
| 42 s 经 `voice-api` HTTP `/v1/audio/transcriptions`（`VOICE_API_SMOKE_PARTS=asr-long`） | 同上（服务内） | int8 | 40.62 s（含 HTTP/解码） | 0.97 | **2958.5 MB** | 3× 标准文案，逐字一致 |
| 42 s 经 `wyoming-bridge` go ASR `transcribeGo`（`TestGoASRLongSmoke`） | 同上（bridge 内） | int8 | 40.81 s | 0.97 | **2981.4 MB** | 3× 标准文案，逐字一致 |

- 对照整段基线（A 表，均为此前独立实验）：13.6 s int8 12.97 s / **3.23 GB**；42 s int8 47.92 s /
  **9.78 GB**；42 s fp32 46.08 s / **9.70 GB**。分段后 42 s 峰值从 ~9.8 GB 降到 ~2.98 GB
  （约 1/3.3，节省 ~6.8 GB），且因为避免了超长序列的大块中间量/GC，本机耗时反而少约 7 s；
  int8 13.6 s 从 3.23 GB 降到 2.68 GB。
- 目标核对：分段后峰值 **< 5 GB** ✓；**int8 < 3 GB** ✓（42 s 2.98 GB、13.6 s 2.68 GB，均为
  `GOMEMLIMIT=3GiB` 下的 VmHWM；42 s 已接近 3 GB，若需更大余量可 `-vad-max-seconds=8`）。
- 文本：42 s 音频是 13.6 s 标准文案 ×3；分段后聚合文本 = 标准文案 ×3（198 个 rune），与整段
  基线（调研阶段 int8/fp32 全文均 3× 正确、无异常空格）逐字一致；13.6 s 为 1× 标准文案，与整段
  基线一致。分段边界落在自然停顿/低概率帧（VAD 活动帧见本机分析），未出现边界丢字/重复。
- VAD 开销：`stt/vad` 单测中真实 Silero 概率（含模型加载）`zh.wav` 5.59 s 约 0.11 s、13.6 s 约
  0.25 s；42 s 1313 帧约 0.7 s 量级（远小于 ASR 40 s）。VAD 模型/状态占堆约 10–30 MB（独立探针
  HeapAlloc 10.3 MB、Sys 26.3 MB）；模型目录只新增 2.2 MB 文件。
- 能量回退（A+B 的 B）：把 `SILERO_VAD_MODEL` 指向不存在的文件（非 strict，触发 `energy-fallback`），
  13.6 s int8：2 段（7.68 + 5.92 s）、13.48 s（RTF 0.99）、VmHWM **2733.0 MB**，文本仍为 1× 标准
  文案、逐字一致；日志含 `mode=energy-fallback vad_loaded=false vad_err="vad: read Silero ..."`。
  即 Silero 模型缺失/加载失败时能量回退可用（VAD 模型存在时优先 Silero）。
- 验证命令（门控；均独立进程、串行）：

```bash
# 13.6 s / 42 s 直接调用（int8；不跑 fp32 42 s 整段）
SENSEVOICE_LONG=1 GOMEMLIMIT=3GiB SENSEVOICE_LONG_MODEL=int8 \
  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  SENSEVOICE_LONG_WAV=/root/n150/work/models/sensevoice/audios/long_3x13s_42s.wav \
  SENSEVOICE_LONG_MAX_RSS_MB=3072 \
  go test ./stt/sensevoice -run '^TestLongAudioReal$' -v -count=1 -timeout 4m

# voice-api 42 s HTTP 烟测（asr-long part；默认 parts 不含它）
VOICE_API_SMOKE=1 VOICE_API_SMOKE_PARTS=asr-long GOMEMLIMIT=3GiB \
  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  go test ./cmd/voice-api -run '^TestSmokeRealBackends$' -v -count=1 -timeout 4m

# bridge go ASR 42 s 烟测
BRIDGE_GO_LONG_SMOKE=1 GOMEMLIMIT=3GiB \
  SENSEVOICE_SMOKE_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  go test ./cmd/wyoming-bridge -run '^TestGoASRLongSmoke$' -v -count=1 -timeout 4m
```

说明：以上峰值都包含测试进程/服务本身的 Go 堆、int8 模型（加载后约 0.97 GB 峰值）与单段推理激活；
每段识别完内存可被后续段复用（`Session` 复用/Go GC），不会随总时长累积。N150 尚未实测，绝对耗时
预计比本机慢 2–3 倍；内存与音频时长**在单段上限内**基本与段长成正比，与总时长无关。

## C. N150 约束与推算（未实测）

N150（`speech-test`）：Intel N150 4 核 E-core、8 GiB 内存；现有 FunASR 服务 RSS ≈ 1.22 GB。
按本机 4 vCPU（Zen5 级）与 N150 单核性能差约 2–3 倍推算：

- 纯 Go fp32 13.6 s 音频：约 **30–50 s**（RTF≈2–4）；int8：约 25–40 s；
  同步/实时体验不可接受；只适合异步/短句/离线。
- 内存：13.6 s fp32 峰值 ~5.2 GB（int8 ~3.2 GB）；42 s 单段 ~9.7 GB → **N150 8 GB 会 OOM**；
  与 FunASR 共存时余量更小。**分段后**（本机 int8，B2）：42 s 峰值约 2.98 GB、13.6 s 约 2.68 GB；
  预计 N150 上激活内存量级相近（模型权重/激活与 CPU 无关；Go 运行时/GC 略有差异），但绝对耗时会慢
  2–3 倍（42 s 分段预计约 2 分钟量级；未在 N150 实测）。
- 因此 N150 落地：
  1. **用本包内置 VAD/能量分段（默认 10 s；想留更多余量可 `-vad-max-seconds=8`）**，优先 int8；
     单请求串行、不并发多推理；不要用 `-vad=false` 跑长音频；fp32 长音频分段未实测（预计峰值
     ~4–5 GB，不建议与 TTS 同进程）。
  2. 复制 `silero_vad.onnx`（2.2 MB）到模型目录 `vad/` 或父目录 `vad/`（自动发现）；没有 VAD
     模型时自动回退能量分段，仍可分段但静音/噪声鲁棒性略弱。
  3. 实时/并发需求优先用 sherpa-onnx/ORT（C++，本机 13.6 s int8 约 0.15–0.20 s，N150 预计
     0.3–0.7 s，显著快于纯 Go 且内存低）；纯 Go 作为离线/低并发/二期。
  4. 如必须纯 Go 实时，需继续优化注意力/GEMM/内存复用并先在 N150 实测 RTF/峰值 RSS。
- 本包**包含** Silero VAD v5 + 能量分段与 `LongTranscriber`（见 README）；仍不含重采样/HTTP 服务。

## 复现命令

```bash
cd /root/n150/onnx-purego-interpreter
export PATH=/root/n150/.venv-onnx/bin:$PATH

# 性能/内存（默认跳过；fp32/int8 分进程，VmHWM 只反映该模型；13.6 s 音频需 SENSEVOICE_AUDIO_DIR）
SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=fp32 go test ./stt/sensevoice -run TestPerfMetrics -v
SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=int8 go test ./stt/sensevoice -run TestPerfMetrics -v

# 基准（模型缺失自动 Skip；13 s 音频较重）
go test ./stt/sensevoice -run '^$' -bench 'BenchmarkTranscribe2s' -benchtime 3x
go test ./stt/sensevoice -run '^$' -bench 'BenchmarkTranscribe13s' -benchtime 1x

# 长音频分段（仅 int8；不要跑 fp32 42 s 整段）与 VAD 单测
go test ./stt/vad -v -count=1
SENSEVOICE_LONG=1 GOMEMLIMIT=3GiB SENSEVOICE_LONG_MODEL=int8 \
  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  go test ./stt/sensevoice -run '^TestLongAudioReal$' -v -count=1 -timeout 4m
```

`TestPerfMetrics` 输出字段：`load`、`first`/`second`（2 s 音频首结果/稳态）、`rtf(first)`/`rtf(second)`、
13.6 s 的 `dur/rtf`、`VmHWM(kB)`（每次阶段后累计峰值）与 `VmRSS(kB)`。

## 验证状态（2026-12-24 17:31，内存压力暂停时）

- 轻量单测（不加载模型）：**全部 PASS**（前端对 KNF 参考、LFR 边界、输入/语言校验、metadata 解析、
  token 表、CTC 解码、错误处理、模型路径解析；`go test ./stt/sensevoice -run '...'` 0.01 s）。
- `go vet ./stt/...`：**通过**。
- 模型集成：`TestModelMetadataAndFormat`（fp32/int8）PASS；`TestFP32` 的 zh noitn、zh ITN、
  en-feature-bin、zh-2s-feature-bin、concurrency 在首次完整运行中 PASS；`int16-2s` 期望值问题已修正
  （拆为 auto 与 `language=zh` 两个子测试）；`TestInt8` 与修正后的全量重跑、`TestPerfMetrics`、
  `Benchmark*` 尚待机器空闲时执行。
- 尚未运行：`go test ./...`（全仓库；会并行运行其它包测试并占用数 GB 内存）；`go vet ./...`。
- 暂停原因：lead 通知容器发生内存紧张（cgroup oom_kill 增加）并正在做 TTS 端到端验证，
  要求先不运行全量模型推理/长音频测试；恢复后按上面的命令补跑并更新本节。

## 长音频/VAD 验证追加（2026-12-24 18:10–18:15）

- `go test ./stt/vad -count=1 -v`：**全部 PASS**（配置校验、自动发现、短音频/关闭透传、能量岛
  分段、低能量切点、纯静音 0 段、`splitRun` 不变量、`activeRuns` 合并；真实 Silero 概率与 ORT
  golden 对照、真实语音分段、噪声回退；约 1.0 s；读取 `work/.../vad/silero_vad.onnx` + `zh.wav`，
  缺失则 Skip）。
- `go test ./stt/sensevoice -run 'TestLongTranscriber|TestJoinSegmentTexts' -count=1 -v`：**全部 PASS**
  （不加载模型；短音频/Disabled 单段透传、分段聚合/空格/tokens/时间戳/ITN、全静音不调 ASR、
  段失败报错、int16 入口；约 0.01 s）。
- `TestLongAudioReal`（`SENSEVOICE_LONG=1`，int8，`GOMEMLIMIT=3GiB`，独立进程）：
  - 13.6 s：PASS，2 段，13.96 s，VmHWM 2677.7 MB，`SENSEVOICE_LONG_MAX_RSS_MB=3072` 断言通过；
  - 42 s：PASS，5 段，40.87 s，VmHWM 2976.4 MB，同断言通过；文本均与整段基线逐字一致。
- `cmd/voice-api`：默认单测 PASS；42 s `asr-long` 真实 HTTP 烟测 PASS（40.62 s，VmHWM 2958.5 MB，
  文本 3× 一致）。
- `cmd/wyoming-bridge`：默认回归 PASS；`TestGoASRLongSmoke` 42 s PASS（40.81 s，VmHWM 2981.4 MB，
  文本 3× 一致）；`TestGoASRSmoke` 2 s 重跑 PASS（`开饭时间`，VmHWM 1090.9 MB；短音频路径未变）。
- 仍未重跑：旧 `TestInt8` 全量、`TestPerfMetrics`、benchmark、`go test ./...`、`go vet ./...`。
  上述“验证状态”只追加新结果，不改变旧模型测试未完成的结论。
