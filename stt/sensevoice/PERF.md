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

> **更新（2026-12-24 18:40）**：本表与 B/B2 中的 int8 耗时/内存是**优化前**基线记录；
> int8 MatMulInteger 与 Where 广播已优化，2 s → ~0.62–0.64 s、13.6 s → ~3.4–3.6 s、
> 13.6 s 长音频分段 → 3.70 s；内存不高于优化前。详见下方 **E 节**。fp32 路径未改动。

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

## E. int8 ASR 内核优化实测（2026-12-24 18:30–18:45，本机，仅 int8）

环境：本机 4 vCPU 容器（cgroup `0,6,20,24`），16 GiB；`GOMEMLIMIT=3GiB`；串行、独立进程；
模型 int8（`model.int8.onnx`）；语音为 `zh.wav` 前 2 s 与 `n150_sample_tts_fp32.wav`（13.6 s）；
**未跑 42 s / fp32 重任务**。期间协作者有编译/其它 op 测试在跑，单次耗时偶有波动；下列
`TestPerfMetrics` 数字为无其它重任务时测得，`asrprof` 复核 13.6 s 为 3.405–3.553 s（RTF 0.25–0.26）。

### profile 热点（优化前，13.6 s int8，`asrprof` CPU/alloc，单次 13.35 s）

| 位置 | CPU flat / 占比 | 备注 |
|---|---:|---|
| `internal/ops.matmulIntegerDense[uint8]` | **10.15 s / 71.2%** | 281 个 MatMulInteger（70 层×4 + ctc_lo），逐元素标量三层循环；M=231（13.6 s）/37（2 s） |
| `microKernel4x8`（float32 GEMM/attention） | 1.29 s / 9.1% | 140 个 float32 MatMul；不在本次范围（gemm SIMD 由协作者处理） |
| `whereDense` + `tensor.BroadcastIndex` | 1.02 s cum（其中 BroadcastIndex flat 0.73 s）/ 7.2% | 140 个 Where，条件 [B,1,1,T] 广播到 [B,H,T,T]、x/y 之一为标量；逐元素 3 次 BroadcastIndex |
| `DynamicQuantizeLinear` | 0.22 s / 1.5% | 281 个；含 `math.Round` |
| binaryOp / softmax / relu / pad 等 | 各 ≤0.3 s | 大量小 op；分配多但 CPU 占比较小 |

分配（13.6 s 单次 `TotalAlloc` 2563 MB）：`binaryOp` 900 MB、`opCast` 372 MB、
`matmulIntegerDense` 输出 307 MB、`transpose` 191 MB、`relu` 126 MB、`whereDense` 115 MB、
`split` 95 MB、`doMatMul` 89 MB、`layerNorm` 64 MB、`softmax` 57 MB、`DynamicQuantize` 56 MB；
VmHWM 3147–3150 MB（优化前）。总分配大头是 elementwise/cast 的小张量，不是矩阵乘输出。

### 优化 1：`MatMulInteger` 内核（`internal/ops/matmul_integer.go` + `opset.go` 注册）

- **语义**：`(A-aZP)*(B-bZP) = A*B - bZP*Σ(A-aZP)`；全程 int32 累加（与原 int64 中间量再转
  int32 按模 2^32 一致），行尾统一减去 `bZP*sumAV`，内层不再逐元素减 bZP。
- **4 行共享 B**：每 4 行一组，k-outer/col-inner，一次 B 行加载服务 4 行（4 路展开 16 路累加）；
  相比单行内核单线程约 **1.9×**（microbench 6.2–6.9 vs 3.3–3.4 GMAC/s；旧 int64 内核 2.5 GMAC/s）。
- **并行**：`makeMatMulInteger(kc)` 走 `KernelConfig.ParallelOpsWorkers()`（nil 配置默认 GOMAXPROCS，
  `UseParallelOps=false` 串行）；m≥4 按 4 行任务组动态调度（13.6 s：M=231 → 58 组；2 s：M=37 →
  10 组），m<4 按行并行；总 MAC < 1M 串行。每个 worker 写独立输出行；结果与串行逐位一致。
- 无额外 B 复制/打包、无新增大缓冲；每次仍只分配 int32 输出（与原实现相同）；`UseParallelOps=false`
  行为由新单测覆盖。

### 优化 2：`Where` 标量+广播快速路径（`internal/ops/unary.go` + 新 `where_fast.go`）

- 针对 `Where(cond, x, y)` 常见形态：x（或 y）为标量广播、另一侧与输出同形、cond 任意广播
  （SenseVoice 自注意力：cond [B,1,1,T]、x 标量、y [B,H,T,T]）。
- cond 索引改为**里程表增量**维护（`whereBroadcastCond`），取代逐元素 3 次
  `tensor.BroadcastIndex`（每次含逐维除法/取模）；cond 与输出同形/标量为常量时走更简分支；
  其他形状保持原通用路径。逐元素选择语义不变（仅索引计算），有 14 组形状 × float32/int32
  与通用广播参考实现逐元素对照测试。

### 优化后结果（int8，`GOMEMLIMIT=3GiB`，无其它重任务）

| 场景 | 优化前 | 优化后 | 文本 |
|---|---:|---:|---|
| `TestPerfMetrics/int8` 加载 | 0.33–0.35 s | **0.329 s** | — |
| 2 s `zh.wav` 首个结果 | 1.33 s（asrprof run0；早前含加载约 2 s） | **0.636 s（RTF 0.318）** | `开饭时间`（一致） |
| 2 s `zh.wav` 稳态 | 2.06 s（此前本机基线）/0.77–0.83 s（仅内核1） | **0.617 s（RTF 0.308）** | `开饭时间`（一致） |
| 13.6 s 整段 | 13.35–13.96 s（RTF 0.98–1.03） | **3.578 s（RTF 0.263）** | 66 rune 标准文案（逐字一致） |
| 13.6 s 长音频分段（`TestLongAudioReal`，2 段） | 13.96 s | **3.703 s（RTF 0.272）** | 逐字一致 |
| 2 s voice-api HTTP 烟测 | 2.379 s（含加载） | **0.986 s（RTF 0.493）** | `开饭时间`（一致） |
| 2 s bridge go ASR 烟测 | infer 2.05 s（load 0.33 s） | **infer 0.60 s（load 0.33 s）** | `开饭时间`（一致） |

- 峰值 RSS（VmHWM）：`TestPerfMetrics/int8` 优化后 after_load 966664 kB（≈944 MiB）、after_2s
  1400820 kB、after_13s 3224976 kB（≈3149 MiB）；asrprof 单次 13.6 s 3147–3150 MB；13.6 s
  长音频分段 2684.1 MB。与优化前同口径（3147–3150 MB / 2678 MB）**持平**，未增加；单次
  `TotalAlloc` 仍约 2563 MB（13.6 s）/395 MB（2 s），mallocs 约 5.0 万/4.0 万，均未增加。
- 加速比：13.6 s 整段约 **3.7–3.9×**（RTF 1.0 → 0.26）；2 s 稳态约 **3.2×**（以 2.06 s 基线）。
  分阶段：int32 + 单行并行版 13.6 s 为 7.25 s；加入 4 行共享 B 后为 4.46–5.99 s（宿主机有编译/测试
  争用；无争用 4.715 s）；再加 Where 快速路径后为 3.4–3.6 s（`TestPerfMetrics` 3.578 s）。
- 文本回归：全量 `TestInt8` PASS（en 特征 `code`、zh ITN 特征、默认 ITN 2 s `开饭时间。`）、
  `TestFP32` 全部 PASS（fp32 路径语义不变）、`TestAutoSelection` PASS；13.6 s/2 s/长音频分段文本
  与优化前逐字一致。`go test ./stt/sensevoice -count=1` **PASS（32.459 s）**；
  `go test ./stt/vad -count=1` PASS（1.027 s）；`go test ./internal/ops -count=1` PASS（0.346 s）；
  `go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'` PASS；`go build ./...`、
  `go vet ./internal/ops ./stt/sensevoice ./stt/vad`、`gofmt -l` 均通过。
- 未重测：42 s 整段/分段（避免 42 s 重任务；优化只改 int8 MatMulInteger 与 Where 广播，不改变
  分段/VAD；预计 42 s 分段会随单段加速而更快，但未验证）；fp32 `TestPerfMetrics`/benchmark 未跑。

### 剩余瓶颈（优化后，13.6 s CPU profile）

1. **`matmulIntegerRows4` 仍占 CPU ~64–72%**（53–54 GMAC 总工作量；4 行共享 B 已达单线程
   ~6–7 GMAC/s，并行受 4 vCPU/共享宿主机负载影响，实际 4-worker 约 1.5–2.5× 单线程）。后续可做：
   8 行/寄存器分块 + B 面板打包（减少 outRow 读改写与 B 重复加载，需要额外 ≤1–4 MB 打包缓冲，
   ctc_lo 12.8 MB 可跳过）、按列分块平衡小 M（2 s M=37 → 10 组/4 worker 约 20% 尾延迟）、
   uint8×uint8 SIMD dot（GOEXPERIMENT=simd；但需避免与协作者 SIMD 文件冲突）。
2. **float32 attention GEMM `microKernel4x8` 占 CPU ~13%**（140 个 float MatMul）；由协作者
   gemm SIMD 优化覆盖，本次未改 conv/gemm 文件。
3. 其余：`DynamicQuantizeLinear` ~1–2%（`math.Round` 主导，改动舍入可能影响 int8 数值，暂不动）、
   binaryOp/softmax/layernorm/pad 各 ≤2%。**分配/GC 不是当前 CPU 主因**：`TotalAlloc` 2.56 GB/13.6 s
   主要来自 900 MB binaryOp + 372 MB Cast 的小张量临时分配；优化它们可降 GC/内存带宽，但
   预计 CPU 收益有限，且需改 `math.go`/`unary.go` 等多处。
4. 内存：13.6 s 整段 3.15 GB（int8 模型 ~0.97 GB + 激活/中间量）；长音频分段 2.68 GB/13.6 s，
   42 s 分段 ~2.98 GB（优化前实测，未重测）；N150 未实测，绝对值随 CPU 慢 2–3×，内存量级相近。

## F. ASR 第二批优化：uint8 AVX2 SIMD（GOEXPERIMENT=simd）与小 M 列切块（2026-12-24 18:52–19:05）

> 说明：本机为 4 vCPU 容器（Zen5，支持 AVX2），`GOMEMLIMIT=3GiB`、串行独立进程；期间协作者
> 的 TTS 编译/短测曾占用 CPU，下列“clean”数字取自无 TTS/编译进程时；同一配置多次运行仍有
> ±5–10% 波动。**42 s / fp32 重任务未跑**；N150 未实测。

### 改动

1. **纯 Go 回退：小 M 列切块**（`internal/ops/matmul_integer.go`，默认构建也生效）
   - 4 行共享 B / 单行内核增加列区间版本（`matmulIntegerRows4Cols` / `matmulIntegerRowCols`）；
   - 当 4 行任务组数 `< workers*4` 且 N≥64 时，按列切 4 块（2 s：M=37 → 10 组 → 40 个任务，
     消除 4 worker 上 3/3/2/2 组的约 20% 尾延迟）；大 M（13.6 s：M=231 → 58 组）仍整行任务。
   - 结果与逐项参考逐位一致；新增小 M/尾部/非 16 倍数 N 测试。
2. **uint8 AVX2 256-bit SIMD（可选构建）**（新 `internal/ops/matmul_integer_simd_amd64.go`，
   `//go:build goexperiment.simd && amd64`；`matmul_integer_simd_fallback.go` 为默认/非 amd64
   回退，返回 false 后走纯 Go）。**不改任何 fp32 gemm / TTS SIMD 文件**。
   - 恒等式：`Σ(A-aZP)(B-bZP) = ΣA*B − bZP*ΣA − aZP*ΣB + K*aZP*bZP`（A、B 为原始 uint8）；
     `A*B≤65025` 用 `Uint16x16.Mul` 精确表示，再宽化为 2×`Uint32x8` 累加（每 16 列 2 个
     累加器），避免 int16 饱和/溢出；`ΣA`/`ΣB` 用同一遍 B 加载累加，修正逐元素完成。
   - 4 行 × 16 列：一次 16 字节 B 加载服务 4 行；B 预打包为 `[panel16][k][16]` 连续布局
     （面板 16 列，k 连续），用 `sync.Pool` 复用缓冲（正常层 ≤1 MB；`ctc_lo` B=12.8 MB
     > 4 MB 上限，跳过打包，走纯 Go 4 行内核；中/小层如 qkv/w1/w2/token 全走 SIMD）。
   - 小 M 同样按列块（4 块）补任务；不足 4 行的尾部仅用纯 Go `matmulIntegerRowCols` 算本列块。
   - 仅 `uint8` 走 SIMD；`int8` MatMulInteger 仍走纯 Go（模型 int8 导出实际 A/B 均为 uint8）。
   - 构建：`GOEXPERIMENT=simd CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build ...`（N150 支持
     AVX2；默认构建不启用，行为与纯 Go 相同）。
3. **未采用：纯 Go 寄存器分块 + B 面板打包**（草稿 `4x4`/`4x8`/`8x4`，B 打包 `[panel][k][pb]`）
   - 微基准实测比现有 4 行共享 B 内核**慢约 2–5×**（并行 10–13 vs 16–23 GMAC/s；Go 寄存器
     溢出 + 打包开销），故放弃；8 行纯 Go 也未继续。SIMD 采用同类 B 面板思路并通过
     `archsimd` 256-bit 获得主收益。

### 结果（`TestPerfMetrics/int8`，clean，`GOMEMLIMIT=3GiB`）

| 指标 | 优化前基线（phase 5） | 默认构建（纯 Go 回退） | **GOEXPERIMENT=simd 构建** |
|---|---:|---:|---:|
| load | 0.329 s | 0.333 s | **0.330 s** |
| 2 s 首结果 / 稳态 | 0.636 / 0.617 s | 0.605 / 0.612 s | **0.354 / 0.364 s** |
| 2 s RTF（首/稳态） | 0.318 / 0.308 | 0.302 / 0.306 | **0.177 / 0.182** |
| 13.6 s 整段 | 3.578 s（RTF 0.263） | 3.437 s（RTF 0.253） | **1.911 s（RTF 0.140）** |
| VmHWM after_load | 966,664 kB | 965,724 kB | 966,308 kB |
| VmHWM after_2s | 1,400,820 kB | 1,403,468 kB | **1,399,388 kB** |
| VmHWM after_13s | 3,224,976 kB | 3,225,020 kB | 3,227,404 kB（+2.4 MB≈0.07%，噪声） |
| 文本 | `开饭时间` / 66 rune | 同左 | 同左（逐字一致） |

- **SIMD 相对默认纯 Go**：2 s 约 **1.7×**、13.6 s 约 **1.8×**；相对 phase 5 基线 13.6 s
  约 **1.87×**（本机 `asrprof` clean 复核：SIMD 2 s 0.337–0.383 s、13.6 s 1.724–1.903 s；
  默认构建 2 s 0.60–0.65 s、13.6 s 3.4–3.9 s，受宿主机争用波动）。
- **长音频分段（13.6 s，VAD 2 段，`TestLongAudioReal`，clean）**：
  - 默认构建：**3.726 s（RTF 0.274）**，VmHWM 2,691,492 kB（2628.4 MB）；
  - SIMD 构建：**2.073 s（RTF 0.152）**，VmHWM 2,745,532 kB（2681.2 MB）；
  - 文本均逐字一致；与 phase 5（3.703 s / 2684.1 MB）相比，SIMD 内存同量级（±0.1–2% 噪声）。
- **2 s 集成烟测（`开饭时间`）**：
  - `cmd/voice-api`（asr-2s）：默认 PASS 0.95 s / VmHWM 1092.4 MB；SIMD PASS 0.69 s / 1096.3 MB；
  - `cmd/wyoming-bridge`：默认 load 0.33 s + infer 0.60 s / 1091.4 MB；SIMD load 0.33 s +
    infer 0.35 s / 1094.1 MB。
- **内存**：SIMD 不增加峰值 RSS（2 s 甚至略低；13.6 s +2.4 MB≈0.07% 噪声；长音频分段与 phase 5
  同量级）。`sync.Pool` 复用打包缓冲（≤1 MB）避免每层分配；2 s 单轮 TotalAlloc 默认 394.8 MB、
  SIMD 395–399 MB（+≤4 MB）；13.6 s 默认 2563.5 MB、SIMD 2578–2582 MB（+0.6–0.7%，GC 节奏/池缓冲），
  VmHWM 持平。
- **测试**（两构建分别跑）：
  - 默认：`go test ./stt/sensevoice -count=1` PASS（32.256 s）；`internal/ops` + `stt/vad` PASS；
    `-race` 目标测试 PASS；`build ./...`、`vet`、`gofmt` 通过。
  - SIMD：`GOEXPERIMENT=simd go test ./stt/sensevoice -count=1` PASS（12.783 s）；`internal/ops` +
    `stt/vad` PASS；`-race` 目标测试 PASS；`build ./...`、`vet` 通过。
  - 新增/补充测试：`matmul_integer_test.go` 的小 M/尾部/非 16 倍数 N/零点边界，以及
    `UseParallelOps` 开关下 uint8（SIMD/纯 Go）与 int8（纯 Go 列切块）对照逐项参考；
    SIMD 路径与参考逐位一致（含 aZP/bZP=0/77/121/255 等）。

### 剩余瓶颈（SIMD 构建，13.6 s CPU profile，2 次合计 8.35 s CPU 样本 / 4.27 s 墙钟）

1. `matmulIntegerSIMD4Uint8` 仍占 CPU 45.8% flat / 49.1% cum（~1.9 s CPU/次；~45 GMAC/s
   有效并行吞吐，已接近纯 Go archsimd AVX2 256-bit 的每 k 指令/内存带宽）；后续可优化：
   - `ctc_lo`（B=12.8 MB）目前跳过 SIMD，纯 Go 占 CPU ~12%（`matmulIntegerRows4Cols` 1.0 s/
     2 次）；可做**按列块按需打包**（只打包任务所需 panel，池缓冲 12.8 MB→按块 ~0.25–0.5 MB）
     而不增加 HWM；或提高打包上限到 12.8 MB（会 +12.8 MB 池内存，需权衡）。
   - 尾部行（M%4；M=231→3 行）仍走纯 Go `matmulIntegerRowCols`（~4% CPU，且 ctc_lo 尾部
     3 行是单线程长路径）；可加 1 行/2 行 SIMD 内核或 4 行尾填充 SIMD。
2. `binaryOp` ~4.8% cum、`opDynamicQuantizeLinear` ~4.8%（`math.Round` + 分配）、runtime GC/scan
   ~5%、softmax/exp/pad/transpose 等各 ≤3%；float32 attention GEMM 经协作者 SIMD 已降至
   `microKernel4x16SIMD` 等约 3–5% CPU。进一步可减少 `binaryOp`/`Cast` 小张量分配（900 MB/
   372 MB）以降 GC，但 CPU 收益有限。
3. 默认构建（未 `GOEXPERIMENT=simd`）13.6 s 仍 ~3.4–3.9 s，MatMulInteger 4 行纯 Go 仍为主
   热点；N150 若继续用默认二进制，只能获得小 M 列切块的少量 2 s 收益，**要用 int8 SIMD 必须
   重建并部署 `GOEXPERIMENT=simd` 二进制**。
4. int8（signed）SIMD 未实现（当前模型 A/B 为 uint8）；如后续有 int8 导出可复用同一恒等式
   （+128 平移）扩展。
5. 42 s 分段/整段、fp32 `TestPerfMetrics`/benchmark、N150 实测均未在本次执行。

## G. ASR 收尾优化：ctc_lo 列块流水打包 + 尾部 1 行 SIMD（2026-12-24 19:24–19:32）

> 改动仅限 `internal/ops/matmul_integer*`；未触碰 fp32 gemm/conv/tap 文件（simd-design 正在改）。
> 实测在 **HEAD e65bbbb + 本次 4 个 matmul 文件** 的干净快照（`/tmp/asr7repo`）上、无 TTS/编译
> 干扰时取得；当前共享工作树含协作者 WIP，完整测试另在共享工作树复跑（均 PASS，见下）。
> 42 s 重任务未跑；N150 未操作（lead 统一测）。

### 改动

1. **`ctc_lo`（B=12.8 MB）按列块流水打包 / 池化**（`matmul_integer_simd_amd64.go`）
   - 普通层整块打包上限从 4 MB 降为 **1 MB**（模型普通层最大恰为 1 MB：w1/w2 `512×2048`）；
     B≤1 MB 且 N%16==0 → `matmulIntegerSIMUint8Full`（整块打包 + 4 行共享 B / 小 M 列切块）。
   - B>1 MB（`ctc_lo` 12.8 MB）→ `matmulIntegerSIMUint8Blocked`：按列块（每块缓冲 ≤512 KB）
     流水，**每块只打包一次**（`[panel16][k][16]`），所有行组任务复用该 B 块（块常驻 L2/L3），
     处理完再打包下一块；缓冲来自现有 `sync.Pool`（池容量仍 ≤1 MB），**不分配 12.8 MB**，
     HWM 不增加。
   - `ctc_lo` 的 N=25055 非 16 倍数：完整 25040 列（1565 面板，25 个 1024 列块）走 SIMD；
     末尾 15 列按行用纯 Go `matmulIntegerRowCols` 补齐（逐位一致）。k=512 时每块
     `1024 列 × 512 × 1B = 512 KB`。
   - 2 s 的 `ctc_lo`（M=37）同样走该块流水（10 行组/块）。
2. **尾部 1/2/3 行 SIMD**：新增 `matmulIntegerSIMD1Uint8`（1 行 ×16 列，同样 ΣAB 恒等式 +
   ΣB 修正）；`SIMUint8Full` / `SIMUint8Blocked` 中不足 4 行的尾部逐行调用它（M=231 → 3 行、
   M=37 → 1 行、ctc_lo 尾部 3 行），不再走纯 Go `matmulIntegerRowCols`。纯 Go 回退路径不变。
3. 未改 `binaryOp`/`Cast` 小张量分配（900 MB/372 MB）：可降 GC/带宽但收益有限（binaryOp 总 CPU
   约 5% 含大量小 op），且分散在 `math.go`/`unary.go` 等多处，按 lead“复杂可先报告不改”保留。
4. 未改 `Where`/`DynamicQuantizeLinear`/fp32 路径；int8(signed) SIMD 仍未实现。

### 结果（int8，`GOMEMLIMIT=3GiB`，clean 快照，`TestPerfMetrics`）

| 指标 | phase 6 默认 | **phase 7 默认** | phase 6 SIMD | **phase 7 SIMD** |
|---|---:|---:|---:|---:|
| load | 0.333 s | 0.336 s | 0.330 s | 0.334 s |
| 2 s 首/稳态 | 0.605 / 0.612 s | 0.604 / 0.636 s | 0.354 / 0.364 s | **0.319 / 0.336 s** |
| 2 s RTF（首/稳态） | 0.302/0.306 | 0.302/0.318 | 0.177/0.182 | **0.160/0.168** |
| 13.6 s 整段 | 3.437 s | 3.616 s | 1.911 s | **1.679 s（RTF 0.123）** |
| VmHWM after_load | — | 975,516 kB | 966,308 kB | 967,196 kB |
| VmHWM after_2s | — | 1,389,588 kB | 1,399,388 kB | 1,400,900 kB |
| VmHWM after_13s | — | 3,224,868 kB | 3,227,404 kB | **3,225,300 kB**（<3.23 GB，≤phase6） |
| 文本 | — | `开饭时间` / 66 rune | 同左 | 同左（逐字一致） |

- **SIMD 相对 phase 6**：13.6 s 1.911 → **1.679 s（−12%）**；2 s 0.354/0.364 → **0.319/0.336 s
  （−10%/−8%）**；相对 phase 5 基线（3.578 s）13.6 s 约 **2.1×**；`asrprof` clean 复核 SIMD
  13.6 s **1.511–1.697 s**（RTF 0.111–0.125）、2 s 0.315–0.370 s；分配 13.6 s 2579–2582 MB、
  2 s 395–399 MB（与 phase 6 相同；无 12.8 MB 整块分配）；HWM 3147–3151 MB（与基线持平）。
- **默认构建**（纯 Go 回退）本次无算法变化，2 s ~0.60–0.64 s、13.6 s ~3.4–3.6 s（噪声内）；
  HWM 不变。
- **长音频分段 13.6 s（VAD 2 段，clean）**：默认 3.675 s（RTF 0.270）/ HWM 2,720,176 kB（2656.4 MB）；
  SIMD **1.825 s（RTF 0.134）** / HWM 2,751,484 kB（2687.0 MB）；文本逐字一致；与 phase 6
  （SIMD 2.073 s / 2681.2 MB）相比耗时 −12%，内存同量级（+6 MB 噪声）。
- **HWM 约束**：SIMD after_13s 3,225,300 kB < 3.23 GB 且不高于 phase 6（3,227,404 kB）；
  2 s 1,400,900 kB（约 1.40 GB）；长音频 2.69 GB；ctc_lo 打包缓冲 ≤512 KB 复用池，无整块 12.8 MB。

### 测试（默认 + SIMD）

- 共享工作树（含协作者当前 WIP）：
  - 默认：`go test ./stt/sensevoice ./stt/vad ./internal/ops -count=1`（`GOMEMLIMIT=6GiB`）：
    PASS（`stt/sensevoice` 46.457 s、`stt/vad` 1.470 s、`internal/ops` 0.639 s）；
  - SIMD：`GOEXPERIMENT=simd ...`：PASS（12.251 s、1.075 s、1.133 s）；
  - `go build ./...`（默认/SIMD）、`go vet ./internal/ops ./stt/sensevoice ./stt/vad`（默认/SIMD）通过。
- 干净快照（HEAD + 本次 4 文件）：
  - 默认：`stt/sensevoice` 40.784 s、`stt/vad` 1.879 s、`internal/ops` 0.559 s，全部 PASS；
  - SIMD：`stt/sensevoice` 14.826 s、`stt/vad` 1.533 s、`internal/ops` 1.036 s，全部 PASS；
  - `go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'`：默认 2.490 s / SIMD 2.445 s PASS。
- `TestPerfMetrics/int8` 与 `TestLongAudioReal`（13.6 s，VAD 2 段，`SENSEVOICE_LONG_MAX_RSS_MB=3072`）
  在干净快照默认/SIMD 均 PASS；文本 `开饭时间` / 66 rune 逐字一致。
- 新增测试：`TestMatMulIntegerSIMDBlockedAndTail`（尾部 1/2/3 行；B=1 MB 边界；B>1 MB 块流水
  且 n%16==0 与 n%16==1 两种列尾；aZP/bZP=0/77/121/255）与逐项参考逐位对照；两构建均 PASS。

### 剩余瓶颈（SIMD，13.6 s CPU profile，3 次合计 11.06 s CPU / 4.76 s 墙）

1. `matmulIntegerSIMD4Uint8` **53.9% flat / 58.4% cum**（已含 ctc_lo；纯 Go 4 行/尾部已从
   top 消失；`matmulIntegerSIMD1Uint8` 1.2%、整块打包 `SIMUint8Full` 1.36%，块打包不显著）。
   现有 4 行×16 列已受 AVX2 16 个 YMM 寄存器限制（4 行 = 8 累加 + 2 ΣB + 临时），进一步要
   8 行/多面板需寄存器分块重构或 AVX512（N150 无）；预计收益递减、风险高，建议停在此处。
2. `binaryOp` ~5.4% cum、`opDynamicQuantizeLinear` ~4.4%（`math.Round` + 分配）、softmax/exp
   ~3.3%、runtime GC/scan ~3%、pad/cast/transpose/opAdd/depthwise 等各 ≤2%；协作者 fp32 SIMD
   kernel（microKernel4x16SIMD/MxN）合计约 4–5%。减少 binaryOp/Cast 分配可降 GC/带宽（900 MB/
   372 MB），但分散且 CPU 上限约 3–5%，本次未改。
3. 默认构建 13.6 s 仍纯 Go ~3.4–3.6 s；N150 需用 `GOEXPERIMENT=simd` 二进制获得本次收益。
4. int8(signed) SIMD 未实现；ctc_lo 末尾 15 列纯 Go（占比 <0.1%，可忽略）；42 s 整段/分段
   本次未重测；N150 未实测（lead 统一测）。
5. N150 参考：phase7 预览时 2 s 1.068 s（RTF 0.534）、13.6 s 6.757 s、42 s 21.103 s；**最新 lead
   实测（int8，4 线程）Go 为 2 s 0.979 s、13.6 s 6.141 s**，sherpa-onnx C++ 2.0.4 为 0.154 s /
   0.929 s（约慢 6.4×/6.6×）。差距主要来自 MatMulInteger 内核（见 QA.md 与下方 H 节）；
   纯 Go 约束下当前已接近上限，不再重构内核。

## H. 质量/参照核对与 N150 性能差距（2026-12-24 19:47–19:52）

> 本轮只做质量/参照核对与文档记录：未改性能代码、未改 `cmd/`、未操作 N150 生产、未 commit。
> 完整一致性表、复现命令与已知差异见 [QA.md](QA.md)。

### 参照核对（lead 在 N150 生产核实）

- N150 `/opt/tts/bin/python` + `sherpa_onnx 2.0.4`，使用与 Go 相同的 `/opt/asr-go/models/sensevoice/
  model.int8.onnx` + tokens：`zh_2s.wav` → **`开饭时间`**；`zh_13_6s.wav` → 标准 66 rune 文案；
  本机 Go fp32/int8 对同一 2 s 片段也均为 `开饭时间`。
- **结论**：`开放时间` vs `开饭时间` 是 **FunASR PyTorch 管线 vs sherpa-onnx ONNX 管线**差异，
  **不是 Go 前端（fbank/LFR/CMVN）或 int8 推理的 bug**；Go 与 sherpa-onnx 2.0.4 在同一 ONNX
  模型上一致。不应据此修改 Go 前端。

### 本机 Go 文本一致性（2026-12-24 19:47–19:52，ITN=false，auto，`GOMEMLIMIT=6GiB`）

- `test_wavs` 整段：zh/ja/ko/yue 的 fp32 与 int8（默认/SIMD）文本完全一致；**en int8 = `...fifty
  pieces of code`，fp32 = `...fifty pieces of gold`**（已知 `gold`→`code`，测试已锁定）；
  auto 检测语言标签分别为 `zh`/`en`/`ja`/`ko`/`yue`，emotion=`NEUTRAL`、event=`Speech`。
- 2 s `zh.wav` 前缀：fp32/int8 均 `开饭时间`；强制 `Language=zh` 时 fp32 `开饭时间早`，int8 默认/
  SIMD 仍 `开饭时间`（强制 hint 的差异仅在本机 fp32 出现；auto 不受影响）。
- 13.6 s `n150_sample_tts_fp32.wav`：fp32 / int8 默认 / int8 SIMD 均为标准 66 rune 文案；
  VmHWM：fp32 5069 MB、int8 3145–3150 MB（本机）。
- 42 s `long_3x13s_42s.wav`：int8 SIMD `TestLongAudioReal`（VAD 5 段）PASS，198 rune = 3× 标准
  文案逐字一致，VmHWM 3,047,232 kB（2975.8 MB）；**42 s 整段/fp32/默认构建未重跑**（整段约
  9.7–9.8 GB，超 N150 8 GB，按约束避免）。
- 空/静音：空 WAV → `ErrEmptyAudio`；1 采样 → `audio too short; need at least 25 ms ...`；
  **原始 `Recognizer.Transcribe` 对 2 s 数字静音输出 `그`（ko / `EMO_UNKNOWN` / `Speech`），三路
  一致，不是空文本**；`LongTranscriber` VAD/能量路径全静音不调用 ASR、返回空文本（
  `TestLongTranscriberAllSilence` PASS）。原始 `Recognizer` 不做 VAD，静音过滤需用 `LongTranscriber`
  或调用方前置 VAD。
- int8 默认与 SIMD 构建在两者都运行过的样本（`test_wavs` 5、2 s、13.6 s、静音）上文本一致
  （SIMD 仅改 MatMulInteger 累加实现，逐位一致）；42 s 仅运行 int8 SIMD 分段。

### N150 性能差距（lead 实测，int8，4 线程）

| 项目 | 2 s | 13.6 s |
|---|---:|---:|
| sherpa-onnx C++ 2.0.4 | **0.154 s** | **0.929 s** |
| 本包 Go（`GOEXPERIMENT=simd`） | 0.979 s | 6.141 s |
| Go / C++ | ≈6.4× | ≈6.6× |

- 剩余差距**主要来自 MatMulInteger 内核**：Go 为纯 Go + `archsimd` AVX2 256-bit 的 uint8
  4 行×16 列内核（`Uint16` 乘 + 宽化到 `Uint32` 累加，无 VNNI 字节点积）；C++/ORT 使用手工优化的
  int8 GEMM（VNNI/多级缓存/寄存器分块等）。
- N150 支持 AVX-VNNI，但 Go 1.26 的 `simd/archsimd` 目前**不提供可用的 uint8×int8→int32
  VNNI/字节点积封装**（其 256-bit API 只有 Uint16 乘法、饱和 `DotProductPairsSaturated` 等，
  无法在 255×255 范围直接得到无饱和 int32 点积）；加上 Go 寄存器/代码生成限制，纯 Go 约束下
  当前 4×16 内核已接近上限。
- 其它项（binaryOp、DynamicQuantizeLinear、softmax/exp、GC、fp32 attention GEMM 等）合计约
  35–40% CPU，但不是与 C++ 差距的主因。**不再尝试重构 matmul 内核**（边界与收益/风险见 G 节）。
- 本机 4 vCPU 容器与 N150 硬件不同，不直接比较绝对耗时；N150 数字由 lead 实测，本机不操作 N150。

## C. N150 约束与推算（未实测）

> 注（2026-12-24 19:52）：N150 已有 lead 的预览/生产参照实测及 C++/Go 对比，见上方 H 节与
> [QA.md](QA.md)；本节是早期按硬件参数做的推算，仅作背景保留。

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


## int8 内核优化验证追加（2026-12-24 18:40–18:45）

- `go test ./stt/sensevoice -count=1 -v`（完整包，含模型；`GOMEMLIMIT=6GiB`，未设置长音频门控）：
  **PASS 32.459 s**；`TestModelMetadataAndFormat` PASS（fp32/int8）；`TestFP32` 全部子项 PASS
  （zh noitn 4.44 s、zh ITN 5.13 s、en-feature 4.34 s、zh-2s-feature 1.38 s、int16-2s 1.34 s、
  language-override-zh 1.34 s、concurrency 2.75 s）；`TestInt8` 全部 PASS（en-feature 1.66 s、
  zh-itn-feature 1.34 s、default-itn-configurable 4.95 s）；`TestAutoSelection` PASS（2.05 s）；
  `TestPerfMetrics`/`TestLongAudioReal` 默认 Skip（需要门控）。
- `TestPerfMetrics`（`SENSEVOICE_PERF=1 SENSEVOICE_PERF_MODEL=int8 GOMEMLIMIT=3GiB`，无其它重任务）：
  **PASS 5.16 s**；load 0.329 s；2 s first 0.636 s / second 0.617 s（`开饭时间`）；
  13.6 s 3.578 s（RTF 0.263）；VmHWM after_load 966664 kB / after_2s 1400820 kB /
  after_13s 3224976 kB。
- `TestLongAudioReal`（`SENSEVOICE_LONG=1`，13.6 s，int8，VAD 2 段，`SENSEVOICE_LONG_MAX_RSS_MB=3072`）：
  PASS；3.703 s（RTF 0.272），VmHWM 2684.1 MB，文本逐字一致；42 s 未重跑。
- `cmd/voice-api` `asr` 2 s 烟测：PASS 0.986 s（RTF 0.493），VmHWM 1092.8 MB，`开饭时间`。
- `cmd/wyoming-bridge` `TestGoASRSmoke` 2 s：PASS，infer 0.60 s（load 0.33 s），VmHWM 1091.4 MB，
  `开饭时间`。
- `go test ./stt/vad -count=1`：PASS 1.027 s；`go test ./internal/ops -count=1`：PASS 0.346 s
  （协作者随后补齐了其 WIP 测试；此前一次运行中 `TestResizeAntialiasOpset18` 失败为协作者未完成
  改动，非本次内核问题）。`go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'`：PASS。
- 新增/修改测试：`internal/ops/matmul_integer_test.go`（参考实现逐位对比：uint8/int8、零/非零
  零点、N 非 8 倍数、3D A、并行阈值、`UseParallelOps` 开关）；`internal/ops/where_fast_test.go`
  （标量 x/y + cond 广播等 14 形态 × float32/int32，与通用 BroadcastIndex 参考逐元素对比）。
- 本次未 commit；协作者的 `internal/ops` 其它 WIP 文件（conv/activation/gemm SIMD 等）未由本次修改。


## ASR 第二批优化验证追加（2026-12-24 19:05）

- 本机默认构建（纯 Go 回退）：`go test ./stt/sensevoice -count=1` PASS 32.256 s；`go test
  ./internal/ops -count=1` PASS 0.398 s；`go test ./stt/vad -count=1` PASS 1.059 s；
  `go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'` PASS 1.279 s；`go build ./...`、
  `go vet ./internal/ops ./stt/sensevoice ./stt/vad`、`gofmt -l` 通过。
- 本机 `GOEXPERIMENT=simd` 构建：`go test ./stt/sensevoice -count=1` PASS 12.783 s；`go test
  ./internal/ops -count=1` PASS 0.928 s；`go test ./stt/vad -count=1` PASS 1.342 s；
  `go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'` PASS 1.247 s；
  `go build ./...`、`go vet ...` 通过（`gofmt -l` 空）。
- `TestPerfMetrics/int8`（clean，GOMEMLIMIT=3GiB）：默认 2 s 0.605/0.612 s、13.6 s 3.437 s，
  VmHWM 965724/1403468/3225020 kB；SIMD 2 s 0.354/0.364 s、13.6 s 1.911 s，VmHWM
  966308/1399388/3227404 kB；文本 `开饭时间` / 66 rune 均一致。
- `TestLongAudioReal`（13.6 s，int8，VAD 2 段，`SENSEVOICE_LONG_MAX_RSS_MB=3072`，clean）：
  默认 3.726 s / VmHWM 2691492 kB；SIMD 2.073 s / VmHWM 2745532 kB；文本逐字一致；42 s 未重跑。
- 2 s 烟测：`cmd/voice-api` 默认 PASS（0.95 s，1092.4 MB）/ SIMD PASS（0.69 s，1096.3 MB）；
  `cmd/wyoming-bridge` 默认 infer 0.60 s（1091.4 MB）/ SIMD infer 0.35 s（1094.1 MB），文本均
  `开饭时间`。
- 说明：期间宿主机有协作者 TTS 编译/短测占用 CPU，同一配置多次运行有 ±5–10% 波动；以上 perf
  数字取无 TTS/编译进程时。默认/`GOEXPERIMENT=simd` 两种构建的全量 `stt/sensevoice` 均 PASS
  （含 TestFP32、TestInt8 全量、TestAutoSelection）；`TestInt8` 期望文本（`code` / zh ITN /
  `开饭时间。`）无回归。N150 需用 `GOEXPERIMENT=simd` 重建 simd 二进制后复测；42 s/fp32 重任务
  未跑；未 commit。


## ASR 收尾优化验证追加（2026-12-24 19:33）

- 共享工作树（含协作者当前 WIP；本机，`GOMEMLIMIT=6GiB`，串行）：
  - 默认：`go test ./stt/sensevoice ./stt/vad ./internal/ops -count=1` → exit 0；
    `stt/sensevoice` 46.457 s、`stt/vad` 1.470 s、`internal/ops` 0.639 s。
  - `GOEXPERIMENT=simd`：exit 0；`stt/sensevoice` 12.251 s、`stt/vad` 1.075 s、`internal/ops` 1.133 s。
  - `go build ./...` 默认/SIMD 通过；`go vet` 默认/SIMD 通过；gofmt 空。
- 干净快照（`git archive HEAD e65bbbb` + 本次 `matmul_integer.go` / `matmul_integer_test.go` /
  `matmul_integer_simd_amd64.go` / `matmul_integer_simd_fallback.go`）：
  - 默认：`stt/sensevoice` 40.784 s、`stt/vad` 1.879 s、`internal/ops` 0.559 s，全部 PASS；
  - SIMD：`stt/sensevoice` 14.826 s、`stt/vad` 1.533 s、`internal/ops` 1.036 s，全部 PASS；
  - `go test -race ./internal/ops -run 'TestMatMulInteger|TestWhere'`：默认 2.490 s / SIMD 2.445 s PASS。
- 干净快照 perf（`GOMEMLIMIT=3GiB`，无 TTS/编译进程）：
  - 默认 `TestPerfMetrics/int8`：load 0.336 s；2 s 0.604/0.636 s（RTF 0.302/0.318）；
    13.6 s 3.616 s（RTF 0.266）；VmHWM = 975,516 / 1,389,588 / 3,224,868 kB。
  - SIMD `TestPerfMetrics/int8`：load 0.334 s；2 s 0.319/0.336 s（RTF 0.160/0.168）；
    13.6 s 1.679 s（RTF 0.123）；VmHWM = 967,196 / 1,400,900 / 3,225,300 kB（<3.23 GB）。
  - `TestLongAudioReal` 13.6 s（VAD 2 段）：默认 3.675 s / 2,720,176 kB；SIMD 1.825 s /
    2,751,484 kB；文本逐字一致。
  - `asrprof` SIMD：13.6 s 1.511–1.697 s（另一次带编译干扰 run0 1.903 s）、2 s 0.315–0.370 s；
    文本一致；HWM 3147–3151 MB；allocation 13.6 s 2579–2582 MB、2 s 395–399 MB。
- 未执行：42 s 整段/分段、fp32 `TestPerfMetrics`/benchmark、N150 实测；binaryOp/Cast 分配优化未改；
  int8(signed) SIMD 未实现；未 commit。


## QA/参照核对追加（2026-12-24 19:52）

- 新增 [QA.md](QA.md)：记录 lead 的 N150 sherpa_onnx 2.0.4 参照核对（`开饭时间`/66 rune；
  `开放时间` vs `开饭时间` 为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，非 Go 前端/int8 bug）、
  本机 Go fp32/int8 在 `test_wavs` 5 样本 + 2 s + 13.6 s + 42 s 长音频分段 + 静音/空输入的
  一致性表、语言 auto/强制 hint 行为、已知 `gold`→`code`、N150 C++ vs Go 性能差距与原因。
- 本机复核摘要：zh/ja/ko/yue fp32=int8；en int8 `code` vs fp32 `gold`；2 s 两模型 `开饭时间`，
  强制 `zh` 仅 fp32 得 `开饭时间早`；13.6 s 三路 66 rune 一致；42 s int8 分段 5 段、198 rune
  =3× 文案一致（VmHWM 2975.8 MB）；int8 默认=SIMD；数字静音原始 `Recognizer` 输出 `그`/ko
  （`EMO_UNKNOWN`），`LongTranscriber` 全静音返回空文本；空/过短音频显式报错。
- N150 参照（lead 实测）：C++ 2 s 0.154 s / 13.6 s 0.929 s；Go 2 s 0.979 s / 13.6 s 6.141 s
  （约慢 6.4×/6.6×）；差距主因是 MatMulInteger 内核（AVX2 4×16 vs C++/ORT；N150 有 AVX-VNNI
  但 Go archsimd 当前不可用）；纯 Go 约束下已接近上限，不再重构内核。
- 本轮未改性能代码、未改 `cmd/`、未操作 N150、未 commit；仅更新 README.md / PERF.md / 新增 QA.md。
