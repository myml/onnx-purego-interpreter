[English](README_EN.md) | [日本語](README_JA.md) | **中文**

# ONNX Pure Go Interpreter

[![Go](https://img.shields.io/badge/Go-1.26+-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)<br>
一个无 cgo、无汇编、无原生依赖的纯 Go ONNX 推理包。

> [!IMPORTANT]
> 本库为纯 Go 实现：默认构建为纯 Go 标量实现；SIMD P0 已落地，但仅 `GOEXPERIMENT=simd` + amd64 + AVX2/FMA 时启用（P1/完整接线待做，见“当前进展”）。<br>
> 因此，与 ONNX Runtime 相比，推理性能通常慢 5～30 倍（具体取决于模型与硬件）。<br>
> 此外，已验证的模型数量有限，不少模型可能无法运行。TTS/STT 运行时目前尚未达到实时或线上替代水平，详见“纯 Go TTS / STT 包”。
>
> 主要适用场景：
> - 小规模模型的推理
> - 需要交叉编译的环境（不支持 cgo 的环境、WASM 等）
> - ONNX 图的分析、可视化与优化验证
> - 教学与验证用途（理解 ONNX 的运行机制、调试等）
>
> 不适合中大规模模型推理，也不适合对高吞吐、低延迟有要求的实际生产场景；<br>
> 本库不以替代 ONNX Runtime 为目标。

## 最新状态（2026-12-25 第十七阶段：5x16 热块 Go 汇编）

> 用户明确放开“最热块用 Go 汇编试用”；该变更仅在 `GOEXPERIMENT=simd && amd64` 构建启用，默认构建仍为纯 Go，数值仍与优化前 bit-identical。

- **`conv1dTap5x16F32`（profile 约 60% flat / 72% cum）新增 AVX2+FMA Go 汇编**：`internal/ops/conv1d_tap_amd64.s` 实现 K=3/7/11、dilation、bias、5 行×16 列内核；`internal/ops/gemm_f32_simd_amd64.go` 入口按 K 分派，`conv1dTap5x16F32Go` 保留为回退（`conv1dTap5x16AsmEnabled` 可切换）；其它 K / 默认构建走原 Go 实现。汇编保留 10 个 YMM 累加器、5 个权重行指针、2 个 B 向量 + 1 个广播 A，FMA 与 bias/写回顺序和 Go 版本一致。**Go assembler 的 FMA 语义经探针确认：`VFMADD231PS a, b, dst` 使 `dst += a*b`。**
- **验证**：新增 `internal/ops/conv1d_tap_asm_amd64_test.go` 直接对比 asm vs Go（K=3/7/11、dilation=1/2、bias 有/无、不同 i/j）全部逐位一致；TTS e2e 与优化前 bit-identical、ORT maxAbs 仍 3.69921e-6；默认+SIMD 全量 `go test ./...` exit 0；`go vet`/`go build`/`git diff --check` 通过；`stt/vad`、`onnx` race 通过。
- **实测**：本机 v00 ABBA 中位 **356.5→263.0ms（约 −26%）**；N150 harness v00 **0.737–0.777s**（上一版 1.198–1.226s，约 −38%）、短句 **0.209–0.211s**（上一版 0.300–0.303s）、三句 **16.05s / maxrss 1445MB**（上一版 23.09s / 1408MB）。**生产完整复测**：TTS `。` **0.224s**、v00 **0.761s（RTF≈0.745，首次快于实时）**、流式 **0.864s**；ASR **0.836/4.968/14.417s**（未受影响）；**FAILURES 0**；峰值 RSS **2.580GB**；页面 200、三服务 active。
- **生产部署**：新 SIMD SHA **`fa18ca79…67bd`**、default `69bd47bd…d248`；备份 `/root/n150-backup-go-cutover/wyoming-bridge-simd-e1a28aba`、`wyoming-bridge.service.before-stage17`；`GOMEMLIMIT=3GiB`/`GOMAXPROCS=4` 保留；Python 两服务保留回滚。**TTS RTF 已 <1，但正式结论仍按质量/稳定性评估（当前为生产端口试运行）；ASR 当前 no-go 维持。**
- **边界**：本次只对最热 5x16 内核试验汇编，未对其他算子/ASR 做汇编；默认构建不使用汇编；若用户要求纯 Go 约束恢复，设 `conv1dTap5x16AsmEnabled=false` 或回退该提交即可。

## 最新状态（2026-12-25 第十六阶段：运行期 float32 缓冲区池）

- **Buffer 复用（已落地）**：新增 `tensor/pool.go`（按 2 的幂容量分级的 `sync.Pool`，`GetFloat32` 零初始化 / `GetFloat32Uninitialized`，单缓冲区上限 32MiB）；`Dense` 增加 `poolable` 所有权、`NewDenseFloat32Pooled`、`MarkNonPoolable`、`ReleaseBuffer`、`SharesBuffer`；`onnx/run_compiled.go` 将输入/权重/子图捕获/图输出标记为不可回收，检测输入-输出及输出间的**缓冲区重叠**（含带偏移 view），并在 `ReleaseSlots` 最后使用点把池化中间张量归还池。**此前的 `ReleaseSlots` 只是提前清引用，这一步才真正复用内存。**
- **接入算子**：`conv1d` 输出使用**零初始化**池缓冲（VAD 的 OC=1/outL=1 Conv 回归验证必须零初始化）；`binary_fast`、float32 activation（Relu/LeakyRelu/Sigmoid/HardSigmoid/HardSwish/Tanh/Elu/Swish/Softmax/PRelu 等）使用池化输出；`Pad` 使用零初始化池缓冲。切片暂不池化。
- **正确性回归（已修）**：buffer 池初版导致 `stt/vad` 静音用例误判；定位为 VAD 的 `If` 子图内 Conv1d 小形状依赖输出零初始化，改为零初始化池缓冲后 `stt/vad`、全量默认/SIMD 测试、race 全通过；音频仍与优化前 **bit-identical**，ORT maxAbs 仍 3.69921e-6。
- **实测**：本机 v00 ABBA 中位 **361.7ms→336.5ms（约 −7%）**；N150 harness v00 **1.198–1.226s**（上一版 1.221–1.229s）、短句 **0.300–0.303s**（上一版 0.311s）；三句文本 **23.09s / maxrss 1408MB**（上一版 23.69s / 1465MB）。代价是池会暂时保留缓冲区，生产完整测试峰值 RSS **2.590GB**（上一版 2.533GB，略高但远低于原 5.88GB），无 OOM。
- **生产复测（第 16 阶段，2026-12-25）**：TTS `。` **0.305s**、v00 **1.250s**、流式 **1.382s**；ASR 2s **0.851s**、13.6s **4.978s**、42s **14.343s**；文本匹配、FAILURES 0；页面 200、三服务 active。最新 SIMD SHA **`e1a28aba…071a`**、default `926ea60b…41ed`；备份 `/root/n150-backup-go-cutover/wyoming-bridge-simd-8a92b7f9` 与 `wyoming-bridge.service.before-stage16`；unit 仍含 `GOMEMLIMIT=3GiB`、`GOMAXPROCS=4`。**TTS 仍不实时（v00 RTF≈1.22）、ASR 当前 no-go，正式结论维持；当前为生产端口试运行，Python 保留回滚。**
- 测试：默认+SIMD 全量 `go test ./...` exit 0；`go test -race ./tensor ./onnx` 通过；`go vet`/`go build`/`git diff --check` 通过；新增 `tensor/pool_test.go`。

## 最新状态（2026-12-24 第十五阶段）

> 以下历史段落（包括第十四阶段“未切生产”）均为当时记录；当前生产端口已按用户要求切到纯 Go 试运行，最新以本块与 [CHANGELOG](docs/CHANGELOG.zh-CN.md) 为准。

- **内存规划（第 1 项，已落地）**：`internal/lowering/plan.go` 新增 `Instruction.ReleaseSlots` 与 `computeReleaseSlots`；`onnx/run_compiled.go` 在每条指令执行完后清空“最后一次消费者”已用完的输入槽位引用（图输出、初始化权重、子图捕获值受保护），让 Go GC 提前回收中间张量；测试 `internal/lowering/release_test.go`。效果：本地三句文本探针峰值 **3.15GB→1.63GB**、GC 后存活堆 **1.78GB→0.64GB**；N150 单跑三句 maxrss **3012MB→1465MB**（约 −51%）；生产完整测试峰值 RSS **5.88GB→2.533GB**；耗时基本不变/略好，音频与优化前 **bit-identical**。
- **细粒度并行（第 2 项，已落地）**：`internal/ops/gemm_f32_simd_amd64.go` 的 `conv1dF32FusedTapGemm` 在直接输出路径按输出列切 2–4 块（按 5 行组数与 worker 数选择），保留 5x16 内核；本机 v00 ABBA 中位 **384.9ms→356.8ms（约 −7%）**；N150 harness v00 **1.221–1.229s**（上一版 1.257s）、短句 **0.311s**；数值 bit-identical、maxAbs 仍 3.69921e-6。持久线程池仍无收益，不引入。
- **生产端口切纯 Go（用户要求试运行）**：`wyoming-bridge.service` 已改为 `/opt/light-tts/wyoming-bridge-purego/wyoming-bridge-simd -listen 0.0.0.0:10300 -ui-listen 0.0.0.0:7860 -tts-backend=go -asr-backend=go -asr-model=int8 ...`；Python `funasr-openai`/`melo-tts-api` 保留运行以便回滚；备份 `/root/n150-backup-go-cutover/`。最新 SIMD SHA **`8a92b7f9…7276e2`**、default `cf64cc74…3c736`。
- **OOM 事件与修复**：15:01:14 生产纯 Go bridge 被 OOM killer 杀（峰值 6.4GB、CPU 3min9s，systemd 自动重启；页面卡死是 N150 swap/负载）。根因：长文本（三个短句合计约 17.25s 音频、N150 约 23.4s）本身需求大 + 之前 42s ASR/多轮 TTS 验证把高水位推到 5.88GB + 生产 unit 当时没有内存上限。已加 `Environment=GOMEMLIMIT=3GiB`、`Environment=GOMAXPROCS=4`；探针证明不是泄漏（GC 后存活堆稳定 0.64GB，RSS 逐渐回落）；内存规划后单跑三句 maxrss 1465MB。
- **生产端口最新验证（第 15 阶段，2026-12-24）**：TTS `。` **0.316s**、v00 **1.279s**（RTF≈1.25，仍约 1.25x 实时）、流式 **1.389s**；ASR 2s **0.781s**、13.6s **4.939s**、42s **14.475s**（RTF≈0.35–0.39），文本全匹配、FAILURES 0；峰值 RSS **2.533GB**；页面 7860 与 Wyoming 10300 正常、三服务 active；**未回滚 Python**。**TTS 仍不实时、ASR 五语种文本差异仍在，正式 go/no-go 结论仍维持 no-go；当前为按用户要求的生产端口试运行，回滚备份保留。**
- 测试：默认+SIMD 全量 `go test ./...` exit 0（STT 25.50s / 9.62s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；新增 `release_test.go`；`tts-e2e` 与 ORT maxAbs 仍 3.69921e-6、与优化前 Go bit-identical。

## 最新状态（2026-12-24 第十四阶段）

> 以下历史段落中的“最新”“B 方案已到上限”等为当时记录；当前最新以本块与 [CHANGELOG](docs/CHANGELOG.zh-CN.md) 为准。

- **新发现并修复的真实开销**：N150 profile 发现，默认**未启用**的 Profiler 仍然在每个 ONNX 节点前后调用 `runtime.ReadMemStats`（`getAllocBytes`）；N150 3 次 TTS 合计约 **0.25s CPU / 1.87% profile**，约 **6% 单次时间**。已改为：只有活跃观察者才逐节点回调，且只有 `WantsAllocStats()` 为真（启用的 Profiler / 需要分配统计的观察者）才读 MemStats。改动：`onnx/observer.go`、`onnx/profiler.go`、`onnx/run_compiled.go`、`onnx/engine.go`；测试 `onnx/observer_test.go`。默认未启用的 Profiler 不触发 `ReadMemStats`；启用 Profiler 仍保留 `AllocBytes`；未知观察者保持原有行为，可用 `AllocStatsObserver` 显式关闭。
- **N150 最新预览（第十四阶段，非生产，已停止）**：SIMD SHA **`30f8f82c…a00353`**、default `b31ce4b6…ff54d`；TTS `。` **0.317s**、v00 **1.257s**（1.022s 音频，**RTF≈1.23，仍约 1.2x 实时，不要写已实时**；上一版 1.317s，约 −4.6%）、流式 **1.379s**（上一版 1.446s）；ASR 2s **0.825s**（RTF 0.412）、13.6s **5.550s**（0.408）、42s **18.266s**（0.435），文本全匹配、FAILURES 0；峰值 RSS **3.361GB**；预览停止、生产 10300/7860/三服务/settings 未变；**未切生产**。**TTS no-go、ASR 当前 no-go 切生产维持**。
- **本机**：`tts-e2e` v00 **419.0ms**（前 424.5ms）、harness 390–420ms、短句 `。` **120.9–128.8ms**（前 148–153ms）；maxAbs 仍 3.69921e-6 / 7.74162e-8 / 7.31088e-8；与优化前 Go 输出 **bit-identical**；默认+SIMD 全量测试 exit 0（STT 26.38s / 10.00s）、`go vet`/`go build`/`git diff --check` 通过。
- **B 方案并未完全到上限**：此前“B 已到上限”的结论被本次 N150 profile 修正；已落地常量折叠、同类型 Cast/单输入 Concat、Pad 并行、观察者分配统计门控。是否还有安全收益需继续看 profile；不做 INT8/量化/汇编（用户选 B），生产仍 Python。

## 本 fork 说明

- **上游项目：** [Kazuhito00/onnx-purego-interpreter](https://github.com/Kazuhito00/onnx-purego-interpreter)
- **本 fork：** [github.com/myml/onnx-purego-interpreter](https://github.com/myml/onnx-purego-interpreter)
- **当前分支：** `feat/opset18`
- **路线图与当前状态：**
  1. **核心运行时、opset 18 目标模型与严格 opset/domain 校验（已落地）**：MeloTTS ONNX 图与 SenseVoice（fp32 / int8）模型已可在纯 Go 运行时跑通；Session 加载期已接入严格 opset/domain 校验（`analysis.ValidateModelOpsets` + `DefaultOpsetPolicy`，加载期报错）。子图 opset 继承、`ai.onnx` 域归一、`com.microsoft` 域的 `Attention` / `RotaryEmbedding` 已支持；默认不限制最大 opset（不拒绝 >18）；MeloTTS 加载 warnings=0。
  2. **SIMD 与 conv 热路径（P0 + tap 融合 conv1d / 1×1 conv 接入 tap / 5x16 + K=1 专用内核 / bias 融合 + 3 行尾 / K 循环 3-tap 展开 / K=5 展开 + bias 广播合并（第九阶段部分落地）/ 图优化 ConstantOfShape+Exp 常量折叠（第十一阶段）/ B 方案同类型 Cast/单输入 Concat 清理 + Pad 并行（第十二阶段）/ ConvTranspose1d / depthwise / elementwise 已优化，P1 / 完整接线待做）**：`internal/ops/gemm_f32_simd_amd64.go`、`gemm_packed_simd_amd64.go` 等已落地；float32、stride=1、group=1 dense `conv1d` 在 SIMD+tiled 下走 **tap 融合**（不再 im2col、不复制 B panel；4x16/4x8/4x4、5x16/5x8/5x4、3x16/3x8/3x4、2x16/2x8/2x4、1x16/1x8/1x4 按 (ic,k) 累加；权重保持原 `[OC][C][K]` 读取；K=3 展开；K=5/7/11 通用分支每次展开 3 tap、保持 (ic,k) 顺序；`outL` 补齐到 8 的倍数（窄尾时 4 的倍数）写私有 scratch 再裁回；`conv1dTapGroupSize` 自适应行分组默认 5 行（`conv1dTap5RowsEnabled` 默认 true），5 行组不足填满 worker 时回退 4 行；门控 `SIMDEnabled() && TiledGEMMEnabled()`；无新增公开 `KernelConfig` 字段；其余走旧 col+GEMM 回退；旧 im2col 直写 packed B 与 strided tap 已移除）。**1×1 conv 接入 tap（TTS 第六阶段）**：`K=1`、`stride=1`、`pad=0`、`outL==L`、`group=1` 且 SIMD+tiled 走 `conv1dF32K1TapGemm`（`conv1dK1TapEnabled` 默认 true；无 im2col/B panel/权重打包；`L%8!=0` 仅 scratch 补齐）；行尾统一 4/2/1 行；4 列 128-bit 窄尾由 `conv1dTapNarrowTailsEnabled` 控制，**默认 false**（本机略慢；N150 可 A/B）；`conv1dParallelMinWork=500000` 包内变量；**6x16 本机慢约 9% 已移除；2x32/4x32 未采用**。**TTS 第七阶段**：5x16 融合内核（10 YMM 累加器+2B+1A=13 寄存器；5x8/5x4）；**K=1 专用无内层循环内核**（`conv1dK1Tap5x16/4x16/2x16/1x16` 等，`conv1dK1FastKernelEnabled` 默认 true，无 for k/无 im2col/B panel/权重打包）；K 循环 3 tap 展开（K=5/7/11）。**TTS 第八阶段**：**bias 融合进 24 个 tap/K1 内核**（签名加 bias；累加器从 0 开始、store 前寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear；maxAbs 逐位不变）；**3 行尾内核 3x16/3x8/3x4**；2x16/1x16 与 8 列尾内核 K 循环按 3 展开（3x16 含 K=3 特化）；本轮未做 Pad/binary/小 OC ConvTranspose 并行（单点 <2%、wall <1–2%，范围外，停止）；`GOAMD64=v3` 本机无稳定收益，不改默认构建。`ConvTranspose1d` 已改为 GEMM + col2im（`UseConvTransposeGEMM` 门控），depthwise conv1d 已用直接内核（`UseDepthwiseKernel` 门控，失败/关闭回退 im2col+GEMM）。新增 **4×16 AVX2+FMA GEMM 微内核**、B panel packing 阈值 `M>=128`、Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退，逐位一致）。默认构建仍为纯 Go 标量；只有 `GOEXPERIMENT=simd` + amd64 + AVX2/FMA（受 `UseSIMD` 开关控制）才启用 SIMD。本机第十二阶段记录（折叠 + noop + Pad 并行）：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；harness 366–413ms）、短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**。**第十三阶段 B 扩展实测基线（无代码变更，差异为 host 波动）**：v00 **385–405ms**（完整日志 **403.16ms**）、短句 **138.81ms**、`a。` **156.41ms**；默认 v00 **3.842s**；maxAbs 仍 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**；B 方案已到上限（剩余安全小优化预期 <1–2%）。**N150 最新仍是 SIMD `4eee82f6…5defed`（第十二阶段，无新 N150 预览）**：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%）、流式 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），文本全匹配、FAILURES 0；峰值 RSS TTS v00 1.971GB、流式 2.405GB、13.6s 3.083GB、42s 3.366GB；无 OOM；预览停止、生产 10300/7860/三服务/settings 未变；**未切生产**；**ASR 当前建议 no-go 切生产**（五语种回归基于更早 511a）。**TTS no-go、ASR 当前 no-go 维持；用户选 B（安全小优化、不做 INT8/汇编）；B 已到上限，若再明显提速只能 A（INT8+VNNI/汇编，质量风险，用户未选）或 C++/ORT。**通用 tiled / `FusedMatMul` 等尚未完全接线；N150 42s 已测（21.083s）；最新默认二进制 `98a5e5c4…` 与 P1/完整接线未在 N150 测试；**PGO 试验未采用**；`GOAMD64=v3` 无稳定收益、不改默认构建（见下文）。
  3. **纯 Go TTS / STT 运行时与接入原型（已落地）**：`tts/melotts`（MeloTTS 前端 + 推理）与 `stt/sensevoice`（SenseVoice fbank/LFR/CMVN/CTC + 推理，fp32/int8）已实现并验证；`cmd/voice-api`（OpenAI 兼容语音 API）与 `cmd/wyoming-bridge`（默认 HTTP 后端保留现网行为，可选进程内纯 Go 后端）已纳入 fork。详见下文。
  4. **尚未完成（开发中 / 计划中）**：N150 **生产切换与完整验收**（生产切换/回滚演练、最新默认二进制 `f024f404…` N150 实测、**最新二进制** `4eee82f6…` 并发/混合/语料/变体复测、完整单二进制非 WAV 上传；最新 N150 仍 `4eee82f6…`，本轮无新二进制；上一版 `f6fe39b4…` 完成第十一阶段预览、`02f2df2c…` 完成第十阶段预览、`1ef1d24b…` 完成第九阶段完整 Wyoming、`511a91c9…` 完成五语种回归/混合/回滚准备、`1b49cb35…` 并发/默认/混合已验证）；TTS/STT 性能优化（**B 方案已到上限**：ConstantOfShape/Exp 折叠、同类型 Cast/单输入 Concat、Pad 并行已完成；B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚，无新代码/新二进制；当前 v00 本机 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms；N150 v00 1.317s、RTF≈1.29 仍约 1.3x 实时；ASR 0.903/5.823/19.298s，仍约实时但慢于 FunASR/sherpa；**ASR 当前建议 no-go 切生产**；约束下剩余安全小优化预期 **<1–2%**；剩余仅非 same-shape binary（2.6ms/0.6% 未改）、共享 bias 广播已做/剩余 A 广播受寄存器限制；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT）；长音频分段生产化（fp32 长音频分段评估等）；SIMD P1 与完整接线、opset 18 P1 剩余项也待完成。**N150 非生产预览已完成（TTS v00 仍约 1.3x 实时、ASR 实时但慢于 FunASR/sherpa）；当前建议 TTS no-go、ASR 当前 no-go 切生产（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚；不整体切双 go），暂不切生产；生产仍使用 HTTP 后端，当前尚未替代线上 TTS/STT 服务。**

> [!NOTE]
> 核心运行时、严格 opset/domain 校验、opset 18 P1 **九批**语义、SIMD P0 + tap 融合 conv1d + **1×1 conv 接入 tap** + **5x16 融合内核 / K=1 专用无内层循环内核 / bias 融合 + 3 行尾 / K 循环 3-tap 展开 / K=5 展开 + bias 广播合并** + **图优化 ConstantOfShape+Exp 常量折叠 / 同类型 Cast 与单输入 Concat 清理 / Pad 并行** + 4×16 微内核 / elementwise SIMD、`tts/melotts`、`stt/sensevoice`（含 uint8 SIMD MatMulInteger / `ctc_lo` 按列块流水打包 / 1 行尾部 SIMD / 小 M 列切块、Where 优化）、`stt/vad` + `LongTranscriber` 长音频分段、`cmd/voice-api`、`cmd/wyoming-bridge` 接入原型，以及 **N150 非生产预览（第十二阶段，最新二进制 `4eee82f6…`）** 已完成；**N150 42s 长音频与完整 Wyoming 事件已实测**，**ASR 本轮 RTF≈0.43–0.46，仍约实时但慢于 FunASR/sherpa**；**N150 ASR 五语种回归（更早 511a）3/7 相同、4/7 不同（`en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 3.7–4.4×），当前建议 ASR no-go 切生产**；**N150 最新预览 ASR 2s 0.903s（RTF 0.452）、13.6s 5.823s（0.428）、42s 19.298s（0.459），文本全匹配；TTS `。` 0.424s、v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时）、流式 1.446s**；**B 方案（第十二阶段已落地：折叠 + noop + Pad 并行）本机 v00 完整 417.6ms；第十三阶段 B 扩展实测基线 v00 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s，maxAbs 仍 3.69921e-6 / 7.74162e-8 / 7.31088e-8；worker 池（ABBA 384.9→392.2ms，慢约 1.9%）与 K=11/7 全展开（整体 <1%）均未达保留阈值、已全部回滚；无新代码/新二进制；B 方案已到上限，剩余安全小优化预期 <1–2%；不做 INT8/量化、不写汇编（用户选 B）**；**与现网 Python 同模型对比：Python TTS v00 0.696s（RTF≈0.68）、sherpa C++ ASR 均更快**；**`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（Go 与 sherpa 一致，详见 [QA.md](stt/sensevoice/QA.md)）**。但 **N150 生产切换/回滚演练、最新默认二进制 `f024f404…` N150 实测、最新二进制 `4eee82f6…` 并发/混合/语料/变体复测、完整单二进制（ffmpeg/非 WAV 上传等）、TTS 性能与剩余热点、长音频分段生产化、SIMD P1/完整接线与 opset 18 P1 剩余项尚未完成**；**PGO 试验未采用**；**`GOAMD64=v3` 本机无稳定收益、不改默认构建**。**建议：不整体切双 go；TTS no-go；ASR 当前 no-go 切生产（仅强需求去 Python/PyTorch 依赖时非关键小流量灰度、保留 FunASR 回滚）；尚未切生产**；当前生产仍为 HTTP 后端，不能替代线上 TTS/STT 服务；已知性能风险见下文。
>
> **中文文档约定：** 函数名与 API 标识符保持英文；新增的函数注释与文档使用中文。本仓库以 `README.md` 为中文主文档，`README_EN.md`、`README_JA.md` 分别保留英文与日文版本（用于对照上游内容；本 fork 的最新进展以本中文 README 为准），`Operators.md` 为中文版算子覆盖文档；本 fork 的变更记录见 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md)；目标模型/硬件特化与调参登记见 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)；MeloTTS 模型图/量化可行性分析见 [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)。

## 当前进展

> 说明：以下“已实现并验证”为本次文档更新时已完成并经验证的能力。**当前尚未替代线上 TTS/STT 服务**；未完成项见“开发中 / 计划中（尚未完成）”。更细的验证数据与性能记录见各包内 README / PERF。

### 已实现并验证

- **严格 opset / domain 校验（Session 加载期）**：`onnx.NewSession` / `NewSessionWithOptions` 加载时调用 `analysis.ValidateModelOpsets` + `analysis.DefaultOpsetPolicy`（实现见 `internal/analysis/opset.go` 及测试）。不支持的算子/域、缺失或冲突的 opset、明显的版本语义矛盾会在加载期报错；未覆盖的 opset 18 语义保留为 `Warnings()` 警告。子图 opset 继承、`ai.onnx` 域归一、`com.microsoft` 域的 `Attention` / `RotaryEmbedding` 已支持；默认不限制最大 opset（**不会拒绝 >18 的模型**）；MeloTTS 加载 warnings=0。
- **opset 18 P1 语义（已落地，九批）**：第一批：`Pad` 18 `axes`（第 4 输入；旧版本忽略；负 padding 仍支持）、10 个 Reduce 的 `noop_with_empty_axes` + axes 来源优先级、`Reshape` 的 `allowzero`、`Split` 18 的 `num_outputs`、`LayerNormalization` 多输出（`Mean` / `InvStdDev`；`stash_type != 1` 明确报错）。第三批：`Resize` 18 的 `axes` 属性、`keep_aspect_ratio_policy`（`stretch` / `not_larger` / `not_smaller`）、`antialias`（`linear` / `cubic`）、非 4D 可分离插值、v10/11/17/18 版本边界与未支持模式显式报错；`Split` 的 `split` 输入校验与 `num_outputs` 互斥；`Cast` 新增 `UINT8` 目标、`float64 → int8`、bool 源归一化。第四批：`Resize` `exclude_outside=1`（v11+；与 axes / antialias / keep_aspect_ratio_policy / coordinate modes 组合，数值对齐 ORT；v10 忽略）、`Split` `num_outputs > axis size` 按 ONNX reference 处理（末尾 0 块；v17 旧路径不变）并增加 analysis `inferSplit` 输出形状校验、`LayerNorm` f64 输入（单/多输出；Mean/InvStdDev 的 `stash_type=1` 输出为 float32；`stash_type!=1` 多输出仍报错）。**第五批**：`Resize` `tf_crop_and_resize` + `roi`（v11+；v10 报错；roi 支持 f32/f64；`extrapolation_value`；与 axes / keep_aspect_ratio_policy / antialias / exclude_outside 等组合，常规组合数值对齐 ORT；越界按 ONNX 参考，测试注释记录 ORT 对部分 extrapolation 组合有差异）；`Pad` `constant_value` 支持 f32/f64/int32/int64/uint8/int8 且保持 dtype（int64 大值/float64 精度不丢）；**`Cast` 修正**：int→int 按 ONNX/ORT 截断回绕（v13/v18/v19 均如此，`saturate` 不影响 int→int）；float→int8/uint8 保留项目既有 `saturate` 夹取（与 ORT 的 float→int 回绕不同，作为已记录的项目约定/偏差写入 [MODEL_SPECIALIZATIONS](docs/MODEL_SPECIALIZATIONS.zh-CN.md)，目标模型不受影响）。**第六批**：`Resize` **`half_pixel_symmetric`**（Resize-19；v18 及更早显式版本报错，analysis 为版本冲突；与 stretch / keep_aspect_ratio / scales / axes / nearest / linear / cubic / antialias / exclude_outside / tf_crop 组合，数值对齐 ORT/Reference；`half_pixel_symmetric` 不再产生 warning）；**`BitwiseAnd` / `BitwiseOr` / `BitwiseXor` / `BitwiseNot` 扩展全部 8 个整型**（int8/int16/int32/int64/uint8/uint16/uint32/uint64；浮点类型报错、操作数类型不匹配明确报错）；**Bitwise 广播仍未实现、`BitShift` 仍仅 uint8**。**第七批**：`Resize` nearest_mode tie 规则修正（`round_prefer_floor` 默认 frac==0.5 取小、`round_prefer_ceil` 取大、`floor`/`ceil`、未知模式报错；Resize-10 无 `nearest_mode`、nearest 等价 floor/asymmetric、忽略 v10 `nearest_mode` 属性）；`Upsample-9` 共享路径改 asymmetric+floor（scale=2 不变、小数 scale 更正确）；`ScatterElements`/`ScatterND` reduction 版本/取值校验（v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错）；`ScatterElements` 支持 int32/int64 indices、负索引、越界/rank/axis/updates shape/dtype 校验；`ScatterND` 接 reduction 校验；analysis 增加版本/取值 conflict 用例；测试 `resize_nearest_test.go`、`scatter_validation_test.go`（新增）。**第八批**：`ConvTranspose` `auto_pad` / `output_shape` 校验/实现（`internal/ops/convtranspose_validate.go`；`opConvTranspose` 入口调用校验；`NOTSET`/`SAME_UPPER`/`SAME_LOWER`/`VALID`、与 pads 冲突报错、`VALID+output_shape` 报错、SAME 公式含 `output_padding`/`output_shape`、`output_shape` 反推 pads 并忽略显式 pads、不可达/长度/非正报错；analysis conflict；已知普通显式 pads 的 2D `output_padding` `[h,w]` `normalizePads` 解释问题仍列剩余，未改性能路径）；`GroupNormalization` 校验与语义修正（`internal/ops/groupnorm_validate.go`、`norm_extra.go`；X/scale/bias f32、三输入、`num_groups>0` 且整除 C、scale/bias 形状一致；v18–20 `[num_groups]`、v21+ `[C]`、未知版本兼容；`stash_type` v<21 携带报错、v21+ 仅 1；**修正 `[num_groups]` 按组展开到 `[C]` 后再算，非均匀 scale/bias 对齐 ORT**；测试 `convtranspose_validate_test.go`、`groupnorm_validate_test.go`）。**第九批**：`Cast` 宽整型目标 `uint16`/`int16`/`uint32`/`uint64`（`internal/ops/cast_wide.go` + `unary.go`；新增整型源 `int16`/`uint16`/`uint32`/`uint64` 接入既有目标；int→int 截断回绕；float→宽整型保留 saturate 偏差，`uint64 >= 2^64` 特判 `MaxUint64`；`CastLike` 自动支持；f16/bf16 仍显式错误）；`BitwiseAnd`/`BitwiseOr`/`BitwiseXor` 多向广播（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 个整型全测；`BitwiseNot` 逐元素）；测试 `cast_wide_test.go`、`bitwise_broadcast_test.go`。测试：`internal/ops/opset18_semantics_test.go`、`internal/analysis/reshape_allowzero_test.go`、`internal/ops/resize18_test.go`、`internal/ops/split_cast_p1_test.go`、`internal/ops/layernorm_f64_test.go`、`internal/ops/cast_saturate_test.go`、`internal/ops/pad_constant_test.go`、`internal/ops/bitwise_types_test.go`、analysis 版本冲突测试。剩余 P1：f16/bf16/f8、float→int saturate 偏差、`saturate` analysis 版本检查、BitShift 非 uint8、Scatter 类型矩阵、ConvTranspose 普通显式 pads 的 2D `output_padding` `[h,w]`、GroupNorm 非 f32、版本化注册/矩阵等。
- **MeloTTS ONNX 图（opset 18）**：已可在本仓库以纯 Go 跑通。为支持该模型新增了 6 个随机算子（`RandomNormal`、`RandomNormalLike`、`RandomUniform`、`RandomUniformLike`、`Bernoulli`、`Multinomial`），补齐了 `Cast` 的 bool/uint8 到 int32/int64/float64 等转换，并为 `ConvTranspose` 增加了 1-D 支持（用于 VITS 波形上采样）。此前对图输出的零噪声对照为外部验证（最大误差约 1e-9 量级），不是仓库内的自动化测试；端到端 TTS 验证见下文。
- **图优化（通用 ONNX；TTS ConstantOfShape+Exp 常量折叠、同类型 Cast/单输入 Concat 清理，第十一/十二阶段已落地）**：`internal/optimize/general.go` 将 `ConstantOfShape`、`Exp` 加入 `foldableOps`，`fold_constants` 可折叠常量形状掩码（TTS 图约 216 个 `ConstantOfShape` + 1 个 `Exp`）；新增 `TestFoldConstantsConstantOfShapeAndExp`（`internal/optimize/passes_test.go`）；**B 方案（第十二阶段）**新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`，pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`），保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat；异类型、类型未知、图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64/bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）；**通用 ONNX 优化、不按模型名**。TTS 静态扫描约 **303 个同类型 Cast、1 个单输入 Concat**，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。本机最新（含折叠 + noop + Pad 并行）：v00 完整 **417.6ms**（采样 400/410/431）；`tts-e2e` v00 **424.5ms**（仅 folding 时 438.6ms；优化前约 450–487ms）、harness 多次 **366–413ms**；短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**（maxAbs old-vs-new=**0**）、与 ORT maxAbs 仍 **3.69921e-6**。**N150 v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写已实时）**，短句 0.424s、流式 1.446s；**本机收益与 N150 不同步；当前 profile 见第十三阶段（B 扩展实测）；旧 profile（TTS 第八阶段）保留为历史**。**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；剩余仅非 same-shape binary（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制）。**第十三阶段（B 扩展实测，未保留；无新代码/新二进制；HEAD `a57ed14`）**：worker 池（临时实现）未达保留阈值（v00 ABBA 中位 384.9→392.2ms，慢约 1.9%；完整日志 403.16→419.31ms 未更快；短句中位 142.2→136.1ms 但含 201.9ms 离群）与 K=11/7 完全展开（微基准 0.5–2.5%，按 FLOPs 整体 v00 预计 <1%，增加 icache 压力）均未采用、已全部回滚；当前 v00 本机 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；maxAbs 不变 3.69921e-6 / 7.74162e-8 / 7.31088e-8。**B 方案已到上限**：约束下继续安全小优化预期 <1–2%；已排除 worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪；最新 N150 仍 `4eee82f6…`、无新预览，TTS no-go / ASR 当前 no-go 维持。图分析归档：[docs/TTS_GRAPH_ANALYSIS.zh-CN.md](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、K11+7+3 91.2%、唯一 2x 路径为 INT8 W8A8、质量风险高；未改报告内容）。
- **conv1d / ConvTranspose1d / depthwise 性能优化（已落地；TTS 第九阶段部分落地：K=5 展开 + bias 广播合并；B 方案 Pad 并行已落地）**：对 float32、stride=1、group=1 dense `conv1d`，SIMD+tiled 下走 **tap 融合**：不再 im2col、不复制 B panel；对输入做一次零 padding 后用融合 tap 微内核（4x16/4x8/4x4、5x16/5x8/5x4、3x16/3x8/3x4、2x16/2x8/2x4、1x16/1x8/1x4）按 (ic,k) 累加；权重保持原 `[OC][C][K]` 直接读取（无需重排/缓存）；每个 C 输出块只 load/store 一次；K=3 展开，K=5/7/11 通用分支每次展开 3 tap、保持 (ic,k) 顺序；`outL` 向上补到 8 的倍数（窄尾时 4 的倍数）写私有 scratch 再裁回；**`conv1dTapGroupSize` 自适应行分组默认 5 行**（`conv1dTap5RowsEnabled` 默认 true），5 行组不足以填满 worker 时回退 4 行；门控 `kc.SIMDEnabled() && kc.TiledGEMMEnabled()`，其余走旧 col+GEMM 回退；无新增公开 `KernelConfig` 字段；输入 scratch 复用、TTS 最大额外几 MB；旧 im2col 直写 packed B 实验（收益不稳定）与 strided tap 路径（短句更慢）已移除。**TTS 第六阶段**：`K=1/stride=1/pad=0/outL==L/group=1` 且 SIMD+tiled 走 `conv1dF32K1TapGemm`（`conv1dK1TapEnabled` 默认 true；无 im2col/B panel/权重打包；`L%8!=0` 仅 scratch 补齐）；行尾统一 4/2/1 行；4 列 128-bit 窄尾由 `conv1dTapNarrowTailsEnabled` 控制，**默认 false**（本机略慢；N150 可 A/B）；`conv1dParallelMinWork=500000` 包内变量；**6x16 本机慢约 9% 已移除；2x32/4x32 未采用**。**TTS 第七阶段**：5x16 融合内核（10 YMM 累加器 + 2B + 1A = 13 个寄存器；含 5x8/5x4）；**K=1 专用无内层循环内核** `conv1dK1Tap5x16/4x16/2x16/1x16` 等（`conv1dK1FastKernelEnabled` 默认 true，无 `for k`/无 im2col/B panel/权重打包）；K 循环 3-tap 展开。**TTS 第八阶段**：**bias 融合进 24 个 tap/K1 内核**（签名加 bias；累加器从 0 开始、store 前在寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear；maxAbs 逐位不变）；**3 行尾内核 3x16/3x8/3x4**；2x16/1x16 与 8 列尾内核的 K 循环按 3 展开（3x16 含 K=3 特化）；**本轮未做 Pad/binary/小 OC ConvTranspose 并行**（单点 <2%、wall <1–2%，范围外，停止）；**`GOAMD64=v3` 本机无稳定收益，不改默认构建**；N150 候选开关：`conv1dTap5RowsEnabled=true`、`conv1dK1FastKernelEnabled=true`、`conv1dTapNarrowTailsEnabled=false`、`conv1dParallelMinWork=500000`。**TTS 第九阶段（部分落地）**：`gemm` 增加 **K=5 展开**（含 2x16/1x16 等既有路径）、**bias 广播 low/high 合并**；保留的 gemm 改动默认启用，maxAbs 仍 3.69921e-6/7.74e-8/7.31e-8；本机复测 `/tmp/tts-v00-s9k5` 455ms、`-s9bm` 487ms、`-s9pad` 450ms（host 波动；上阶段 450–483ms），**无明确可复现提升**；N150 最新 v00 1.411s（上一版 1.444s，约 −2.3%，含轮次噪声）；**Pad 并行实验曾因 subagent 失败未验证/未合入（第九阶段历史状态）；该能力已在第十二阶段 B 方案验证并落地（`padDenseWithMode` 并行、`pad_parallel_test.go`，见上）。**`GOAMD64=v3`、窄尾、4 行、并行阈值 A/B 均无净收益（见下）。**TTS 第十一阶段（图优化，已落地）**：`internal/optimize/general.go` 将 `ConstantOfShape`、`Exp` 加入 `foldableOps`，`fold_constants` 可折叠常量形状掩码（TTS 图约 216 个 ConstantOfShape + 1 Exp）；新增 `TestFoldConstantsConstantOfShapeAndExp`；**通用 ONNX 优化、不按模型名**；本机 `tts-e2e` 零噪声 v00 **438.6ms**（优化前约 450–487ms）、harness 多次 **406/416/425ms**（约 −8～10%）、短句 `。` **147.8ms**（优化前 157.8ms）；与优化前 Go 输出 **bit-identical**（maxAbs old-vs-new=0）、与 ORT maxAbs 仍 **3.69921e-6**；默认构建未单测；**N150 v00 1.432s（上一版 1.411s，+1.5% 轮次噪声/无明确 v00 收益）**，短句 0.435s、流式 1.421s（本机收益与 N150 不同步，如实记录）。**B 方案低风险优化（第十二阶段，已落地；用户选 B，不做 INT8/汇编）**：新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`，pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`）保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat；异类型/类型未知/图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64 同型、bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）；TTS 静态扫描约 303 个同类型 Cast、1 个单输入 Concat，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel(len(out), workers, ...)` 按输出区间并行，`padParallelMin=2048`，`activeActConfig.ParallelOpsWorkers()` 优先否则 `GOMAXPROCS`，`UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；测试 `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）。直接测 TTS 154 个 Pad：v00 串行 18.22ms → 并行 9.68ms；TTS ABBA v00 中位 411.6→400.3ms（约 −2.7%），短句持平。非 same-shape `binaryOp.func4` 未改（v00 124 次/累计 2.59ms，约 0.6%；短句 248 次/1.79ms；降阈值收益 <0.5%，停止）；共享 bias 广播已在 `289a271`（每行 low/high 合并，5x16 每 tile 10→5 次），本轮无新内核改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 更慢，停止。**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）。** **第十三阶段（B 扩展实测，未保留；无新代码/无新二进制；HEAD `a57ed14`）**：用户选 B 后两项 B 扩展均未达保留阈值、已全部回滚——（1）**可复用 worker 池**（临时实现）：当前 TTS v00 profile wall **428.96ms**、CPU **1.02s**、平均约 **2.38 核**（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` **60.78% flat / 72.55% cum**，Load **7.84%**、memmove/Store **3.92%**、microKernel4x16 **2.94%**、Pad 闭包 **2.94%**、futex **1.96%**、schedule/goexit0 **2.94%**，scheduler/goroutine 相关约 **3–5%**。池化 ABBA：v00 6 次 baseline **405.49/405.74/380.75/380.77/386.58/383.20，中位 384.9ms**；池化 **394.48/411.31/362.23/400.39/389.89/373.76，中位 392.2ms（慢约 1.9%，未达 ≥3%）**；短句中位 142.2→136.1ms 但含 201.9ms 离群；完整日志 v00 **403.16→419.31ms 未更快**；goroutine 创建不是主要成本，channel 唤醒/WaitGroup/原子调度抵消收益，**不采用**。（2）**K=11/7 完全展开**（未改代码）：当前 5x16 通用分支已 5-tap→3-tap→1-tap 展开（K=5→5、K=7→5+2、K=11→5+5+1；K=3 专用全展开）；微基准 K=11 当前 3916–3974ns vs 全展开 3871–3920ns（0.5–1.5%），K=7 2623–2631 vs 2556–2572ns（2.5%）；按 FLOPs 加权整体 v00 预计 **<1%**，且增加 icache 压力，**不采用**；4-tap 不如现有 5-tap，K=5 已是单次 5-tap。**B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 138.81ms、`a。` 156.41ms；默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**；剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；在“不做 INT8/量化、不写汇编、不改模型/音质、5x16 已用 13/16 YMM”约束下，继续安全小优化预期 **<1–2%**；**B 方案已到上限**。已排除/无收益：worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪。**本轮无新代码/新二进制、无新 N150 预览；最新 N150 仍 SIMD `4eee82f6…5defed`（v00 1.317s、RTF≈1.29、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s；未切生产）。** `ConvTranspose1d` 为 GEMM + col2im（支持 stride / dilation / 正负 pad / `output_padding` / `output_shape` / group / bias；`UseConvTransposeGEMM` 门控，关闭回退原标量散射）；depthwise conv1d 用直接内核（`UseDepthwiseKernel` 门控，失败/关闭回退 im2col+GEMM）；tap 不适用时保持 im2col+GEMM / K=1 直接输入路径。**MeloTTS 实测（本机 4 vCPU，零噪声，第十二阶段 / B 方案已落地）**：v00 完整 **417.6ms**（采样 400/410/431）；`tts-e2e` 零噪声 v00 **424.5ms**（仅 folding 时 438.6ms；优化前约 450–487ms）、harness 多次 **366–413ms**；短句 `。` **137.0ms**（采样 128.6–137.2；仅 folding 时 147.8ms，优化前 157.8ms）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**（maxAbs old-vs-new=0）、与 ORT maxAbs 仍 **3.69921e-6**。**B 方案（第十二阶段）**：（a）`internal/optimize/noop_cast.go`（`eliminateNoopCast`，pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`）保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat，异类型/类型未知/图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64 同型、bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）；TTS 静态扫描约 303 个同类型 Cast、1 个单输入 Concat，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。（b）`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel(len(out), workers, ...)` 按输出区间并行；`padParallelMin=2048`；`activeActConfig.ParallelOpsWorkers()` 优先，否则 `GOMAXPROCS`；`UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；新增 `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）。直接测 TTS 154 个 Pad：v00 串行 **18.22ms** → 并行 **9.68ms**；TTS ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。**非 same-shape `binaryOp.func4` 未改**：实测 v00 仅 124 次/累计 **2.59ms**（约 0.6%），短句 248 次/1.79ms；降阈值收益 <0.5%，停止。**共享 bias 广播已在 `289a271`**（每行 low/high 合并，5x16 每 tile **10→5 次**），本轮无新内核改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 已更慢，停止。**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**。**N150 TTS 构建变体 A/B/C/D/E（tts-analysis，干净 `3d98c26` 副本；变体测试时当前默认 `1ef1d24b…`；已清理）**：当前默认仍最好/并列最好；A 窄尾 v00 +0.8%、B 4 行 +6.3%、C 并行阈值 200k +0.2%、D `GOAMD64=v3` +2.2%、E A+C +1.3%；相对当前默认 A/C/E v00 慢 0.5–1.6%、短句差 −0.6%~+0.8%；B 明确慢 6.3%，D 无稳定收益；**不改默认/不为 N150 特化**；热态当前默认 `。` 0.4880/0.4668s、v00 1.5269/1.4924s（同轮 lead 0.461/1.444），干净 base 0.4991/0.4684s、1.5316/1.4977s；TTS-only 峰值 1.69–2.11GB、avail 4669–5074MB；记录见 `/root/n150/work/n150-tts-variants-phase9.md`（未入库）。**N150 最新预览（第十二阶段，最新 SIMD `4eee82f6…5defed`；默认 `f024f404…12152f` 未 N150 实测）**：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%）、流式 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），文本全匹配（42s 3× 逐字），FAILURES 0；峰值 RSS TTS v00 1.971GB、流式 2.405GB、13.6s 3.083GB、42s 3.366GB；无 OOM；预览已停止、11300/17860 关闭；生产 10300/7860/三服务/settings 未变；**未切生产**。**本机 B 方案收益与 N150 不同步，不要写 N150 因 B 方案显著变快；N150 最新仍 SIMD `4eee82f6…`（第十二阶段，无新预览/无新二进制）：v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写已实时）、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s；未切生产。** **第十三阶段（B 扩展实测，未保留；无新代码/新二进制；HEAD `a57ed14`）**：两项 B 扩展均未达保留阈值、已全部回滚——（1）可复用 worker 池（临时实现）：profile wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；ABBA v00 baseline 405.49/405.74/380.75/380.77/386.58/383.20 中位 **384.9ms**，池化 394.48/411.31/362.23/400.39/389.89/373.76 中位 **392.2ms**（**慢约 1.9%，未达 ≥3%**）；短句中位 142.2→136.1ms 但含 201.9ms 离群；完整日志 v00 **403.16→419.31ms 未更快**；goroutine 创建不是主要成本，channel 唤醒/WaitGroup/原子调度抵消收益，不采用。（2）K=11/7 完全展开（未改代码）：当前 5x16 通用分支已 5-tap→3-tap→1-tap 展开（K=5→5、K=7→5+2、K=11→5+5+1；K=3 专用全展开）；微基准 K=11 当前 3916–3974ns vs 全展开 3871–3920ns（0.5–1.5%），K=7 2623–2631 vs 2556–2572ns（2.5%）；FLOPs 加权整体 v00 预计 **<1%**，增加 icache 压力，不采用；4-tap 不如现有 5-tap，K=5 已是单次 5-tap。**B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**；默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**。当前 TTS v00 profile（B 扩展实测）：wall 428.96ms、CPU 1.02s、平均约 2.38 核；`conv1dTap5x16F32` **60.78% flat / 72.55% cum**，Load **7.84%**、memmove/Store **3.92%**、microKernel4x16 **2.94%**、Pad 闭包 **2.94%**、futex **1.96%**、schedule/goexit0 **2.94%**，scheduler/goroutine 相关约 **3–5%**。剩余：5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；在“不做 INT8/量化、不写汇编、不改模型/音质、5x16 已用 13/16 YMM”约束下，继续安全小优化预期 **<1–2%**；**B 方案已到上限**。已排除/无收益：worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪。旧 profile（TTS 第八阶段）保留为历史；最新默认二进制 `f024f404…` 未 N150 实测。**当前 Python 生产版 TTS 仍更快（Python v00 0.696s RTF≈0.68/`。` 0.179s）；TTS no-go**；**ASR 当前 no-go 切生产**；**N150 v00 仍约 1.3x 实时（RTF≈1.29），不要写已实时；生产仍 Python，未切。**
- **SIMD 内核与 elementwise 优化（已落地）**：4×16 AVX2+FMA GEMM 微内核、B panel packing 阈值 `M>=128`（通用 tiled GEMM/回退路径；tap 融合 conv1d 不再走 B panel）、Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退逐位一致）、ASR uint8 AVX2 MatMulInteger（4 行×16 列；普通层 ≤1MB 整块打包；`ctc_lo` 按列块流水 ≤512KB、不分配 12.8MB；尾部 1/2/3 行 1 行 SIMD；int8 signed 仍纯 Go）与纯 Go 小 M 列切块。**B 方案（第十二阶段，已落地）**：图优化 ConstantOfShape/Exp 折叠 + 同类型 Cast/单输入 Concat 清理 + Pad 并行；本机 v00 完整 **417.6ms**（采样 400/410/431）、`tts-e2e` 424.5ms（仅 folding 438.6ms）、harness 366–413ms、短句 **137.0ms**、`a。` **163.7ms**；默认构建 v00 3.638–3.735s；maxAbs v00 **3.69921e-6** / 短句 7.74162e-8 / `a。` 7.31088e-8（默认 8.769e-6 / 7.497e-8 / 6.729e-8）；与优化前 Go **bit-identical**、ORT maxAbs 仍 3.69921e-6。**第十三阶段 B 扩展实测（未保留；无新代码/新二进制；HEAD `a57ed14`）**：worker 池未达保留阈值（ABBA v00 中位 **384.9→392.2ms**，慢约 1.9%，未达 ≥3%；短句中位 142.2→136.1ms 含 201.9ms 离群；完整日志 403.16→419.31ms 未更快）与 K=11/7 完全展开（微基准 0.5–2.5%，整体 v00 预计 <1%，icache 压力）均未采用、已全部回滚。当前 TTS v00 profile（B 扩展实测）：wall **428.96ms**、CPU **1.02s**、平均约 **2.38 核**（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` **60.78% flat / 72.55% cum**、Load **7.84%**、memmove/Store **3.92%**、microKernel4x16 **2.94%**、Pad 闭包 **2.94%**、futex **1.96%**、schedule/goexit0 **2.94%**，scheduler/goroutine 相关约 **3–5%**；旧 profile（TTS 第八阶段）保留为历史。**B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**；剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；约束下继续安全小优化预期 **<1–2%**；**B 方案已到上限**。已排除/无收益：worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪。**PGO 试验未采用**；`GOAMD64=v3` 本机无稳定收益、不改默认；**最新 N150 仍 `4eee82f6…`（无新预览）：v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时）/ 短句 0.424s / 流式 1.446s；ASR 0.903/5.823/19.298s；TTS no-go、ASR 当前 no-go 切生产维持；生产仍 Python，未切。**
- **纯 Go TTS 运行时（`tts/melotts`）**：MeloTTS 文本前端 + ONNX 推理 + 后处理已落地。默认规则顺序 `date, number, phone, new_heteronym`，`noise_scale=0.667` / `noise_scale_w=0.8`、`length_scale=1.0`、`silence_scale=0.2`；输出 44.1k mono float32；面向中文/英文混合；TTS 图含 5 个 ConvTranspose 与约 14 个随机源（`noise_scale=0` 时仍 2 个，zero-noise 并非完全确定）；**5 个 ConvTranspose 中只有首个 1D（`/dec/conv_post`）**。已知限制：`zero-noise` 与 ORT 仍有 3.69921e-6 maxAbs 差异；极短文本 `。`/`a。` 的 Pad 负 padding（裁剪）已修复；无 bf16/int8/量化、无外部依赖模型；SIMD 仅可选。**B 方案（第十二阶段）**：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；优化前约 450–487ms）；短句 `。` **137.0ms**（采样 128.6–137.2；仅 folding 147.8ms，优化前 157.8ms）、`a。` **163.7ms**；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**（默认 8.769e-6 / 7.497e-8 / 6.729e-8）；与优化前 Go **bit-identical**；ORT 基线 v00 3.69921e-6。**第十三阶段 B 扩展实测（未保留；无新代码/新二进制；HEAD `a57ed14`）**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变；worker 池（ABBA 384.9→392.2ms，慢约 1.9%）与 K=11/7 全展开（整体 <1%）均未达保留阈值、已全部回滚；**B 方案已到上限**（剩余安全小优化预期 <1–2%）；不做 INT8/量化、不写汇编（用户选 B）；现实大幅提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。**N150 最新仍是 `4eee82f6…`（无新预览）**：v00 **1.317s**（RTF≈1.29，仍约 1.3x 实时，不要写已实时；上一版 1.432s，约 −8%）、短句 **0.424s**、流式 1.446s；**与现网 Python 同模型对比：Python TTS v00 0.696s（RTF≈0.68）更快；TTS no-go**；**仍未切生产，不能宣称可替代线上**。
- **纯 Go STT 运行时（`stt/sensevoice`，含 ASR 优化/QA）**：fbank/LFR/CMVN/CTC 纯 Go，支持 fp32 / int8；默认 `Language=auto`、`ITN=false`；长音频默认经 `stt/vad` + `LongTranscriber` 分段（≤10 s）；`cmd/voice-api` / `cmd/wyoming-bridge` 已默认接入。**ASR 优化（已落地，第四阶段；本轮未再改性能代码）**：`MatMulInteger` int32 累加、去掉逐元素减 bZP、4 行共享 B、4 路展开、按 4 行任务组并行（KernelConfig 尊重 `UseParallelOps` / `MaxThreads`）；**uint8 AVX2 256-bit SIMD**（`GOEXPERIMENT=simd && amd64`；4 行×16 列、`Uint16x16.Mul` + 2×`Uint32x8` 累加；普通层整块打包上限 **1MB**，**`ctc_lo` 等大 B 按列块流水打包**（每块 ≤512KB，pool 复用，不分配 12.8MB；每块打包一次、所有行组复用；末尾 0–15 列（`ctc_lo` 15 列）纯 Go 补齐）；**尾部 1/2/3 行用 1 行 SIMD 内核 `matmulIntegerSIMD1Uint8`**；int8 signed 仍纯 Go；默认/非 SIMD fallback 文件）；**纯 Go 小 M 列切块**（默认构建也生效，2s M=37 减少尾延迟）；`Where` 标量/广播快速路径（里程表增量索引）。本机 int8 clean：默认 2s 0.604/0.636s、13.6s 3.616s；SIMD **2s 0.319/0.336s（RTF 0.160/0.168）、13.6s 整段 1.679s（RTF≈0.123）**；13.6s 分段 SIMD **1.825s / 2.687GB**；文本 `开饭时间` / 66 rune 逐字一致；VmHWM after_13s **3,225,300kB**（≤阶段六；after_2s 1,400,900kB，after_load 967,196kB）；TotalAlloc 同量级；相对阶段六 SIMD 再降 8–12%。`binaryOp`/Cast 分配优化**未改**（上限约 3–5%，风险/收益不划算）。剩余瓶颈：`matmulIntegerSIMD4Uint8` 53.9% flat / 58.4% cum（已含 `ctc_lo`）；尾部/纯 Go 4 行已从 top 消失；int8 signed SIMD 未实现、binary/DynamicQuantize 各约 5%；**建议性能优化到此收尾，不再重构 matmul 内核**。最新数据见 [PERF.md](stt/sensevoice/PERF.md)、[README](stt/sensevoice/README.md) 与 QA 参照 [QA.md](stt/sensevoice/QA.md)。**N150 最新 ASR（第十二阶段）2s 0.903s（RTF 0.452）、13.6s 5.823s（0.428）、42s 19.298s（0.459），文本全匹配；仍约实时但慢于 FunASR/sherpa；N150 五语种回归（上一版 `511a91c9…`）3/7 相同、4/7 不同（`en gold→code`、`ja/ko/zh_2s` 差异；Go 稳态慢 FunASR 3.7–4.4×、慢 sherpa C++ 约 6–6.6×）；`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（Go fp32 也 `开饭时间`，Go 与 sherpa C++ 一致）；ASR 当前建议 no-go 切生产（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚；不整体切双 go）。** 不要关闭 VAD/直接用 `Recognizer.Transcribe` 整段跑 42 s（约 9.7–9.8 GB，N150 8 GB 必 OOM）。
- **N150 非生产预览（第十二阶段，最新二进制，已完成，未切生产）**：最新 `wyoming-bridge-simd`（SHA `4eee82f6…5defed`；同轮默认二进制 `f024f404…12152f`，本轮未单独 N150 实测）重跑同一完整 Wyoming 全链路脚本；预览 11300/17860 + 独立 settings，`GOMEMLIMIT=3GiB GOMAXPROCS=4`；现网 10300/7860、三服务与 settings 全程未动；预览已停止、端口已释放。实测：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 **−8%**）、流式输入 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（RTF 0.428）、42s **19.298s**（RTF 0.459），文本分别全匹配（42s 3× 标准文案逐字一致），FAILURES 0；峰值 RSS：TTS v00 后 **1.971GB**、流式后 **2.405GB**、13.6s 后 **3.083GB**、42s 后 **3.366GB**；无 OOM；停止后生产 HTTP 200 / 服务 active。**结论：ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa；TTS v00 约 1.317s / 1.022s 音频（RTF≈1.29），仍约 1.3x 实时（不要写已实时）；TTS 仍是切生产的主要门槛；ASR 当前建议 no-go 切生产、TTS no-go 维持；生产仍 HTTP 后端，未切生产。** **B 方案低风险优化（第十二阶段，已落地）**：同类型 Cast/单输入 Concat 清理、Pad 并行；本机最新 v00 完整 **417.6ms**（采样 400/410/431）、`tts-e2e` 424.5ms、harness 366–413ms、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s；bit-identical 于优化前 Go、ORT maxAbs 仍 3.69921e-6；TTS 静态扫描约 303 个同类型 Cast、1 个单输入 Concat，**实际删除数量未单独统计**；Pad 并行：TTS 154 个 Pad v00 串行 18.22ms → 并行 9.68ms，ABBA v00 中位 411.6→400.3ms（约 −2.7%），短句持平；非 same-shape binary 未改（v00 124 次/2.59ms，约 0.6%）；共享 bias 广播已在 `289a271`（5x16 每 tile 10→5 次，无新内核改动）；**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**。**上一版 `f6fe39b4…`（阶段十一）预览历史**：TTS `。` 0.435s / v00 1.432s / 流式 1.421s；ASR 0.931/6.131/20.273s；RSS 1.983/2.390/3.120/3.406GB；**阶段十 `02f2df2c…`**：TTS 0.455/1.411/1.477s；ASR 0.944/7.027/21.083s；RSS 1.998/2.380/3.118/3.404GB；**阶段九 `1ef1d24b…`**：TTS 0.461/1.444/1.505s；ASR 0.934/6.104/20.380s；RSS 1.996/2.389/3.121/3.404GB；**阶段八 `511a91c9…`**：TTS 0.472/1.540/1.622s；ASR 0.932/6.308/20.454s；RSS 1.987/2.401/3.118/3.402GB。**最新 `4eee82f6…` 未重复语料/混合/并发/变体测试；最新默认 `f024f404…` 未 N150 实测。** 与现网 Python/sherpa 对比：Python TTS v00 0.696s（RTF≈0.68）/`。` 0.179s；sherpa-onnx 2.0.4 C++ 同模型 2s `开饭时间` 0.144–0.154s、13.6s 标准 66 rune 0.889–0.970s，与 Go 一致；**当前 Python/Sherpa 更快**。详见下方“N150 非生产预览实测”、[TTS_GRAPH_ANALYSIS](docs/TTS_GRAPH_ANALYSIS.zh-CN.md) 与 [QA.md](stt/sensevoice/QA.md)。
- **N150 ASR 五语种回归 + 混合后端 + 回滚准备（更早 `511a91c9…`；非最新 `4eee82f6…`；已清理；最新未重复）**：7 个 WAV（`zh/en/ja/ko/yue` + `zh_2s`/`zh_13_6s`，上传到 `/tmp/asr-regression/`，未覆盖模型目录），FunASR HTTP 8001 vs 纯 Go 混合预览 `http TTS + go ASR`；**3/7 相同、4/7 不同**：`zh.wav` 两者均 `开饭时间早上九点至下午五点`（同）；`en.wav` FunASR `gold` vs Go int8 `code`（int8 退化，明确差异）；`ja.wav` 有差异（此前 fp32/Go 同样差异）；`ko.wav` FunASR 词内空格异常 vs Go 正常；`yue.wav` 同；`zh_2s.wav` FunASR `开放时间` vs Go `开饭时间`（已确认 FunASR PyTorch vs sherpa-onnx ONNX 管线差异）；`zh_13_6s.wav` 同（66 字）。耗时：FunASR 0.262–1.517s、Go 1.026–5.662s（Go 稳态慢 3.7–4.4×；FunASR 服务已运行、非真正冷启动；Go 首次 1.058s/warm 1.026s）；**不是 CER/WER 评测，仅 7 条样本，不能推断整体质量**。混合：`http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）、VmHWM 2,975.1MB / 最低 avail 3,890.5MB（含 13.6s Go ASR）；`go TTS + http ASR` TTS 短 0.558s / v00 1.624s、ASR 0.492s（`开放时间`）、HWM 1,152.9MB / avail 5,712.2MB；两方向可用、无 OOM/重启。回滚备份：N150 `/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `/root/n150/work/n150-asr-regression.md` §4.2（工作区记录，未入库；未执行任何 systemctl 改动）。**go/no-go 更新：ASR 从此前“有条件 go”收紧为“当前建议 no-go 切生产”**（`en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 3.7–4.4×）；仅保留“若强需求去 Python/PyTorch 依赖”时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，**不整体切双 go**；TTS no-go 维持。**最新 `4eee82f6…` 未重复语料/混合/并发测试；最新默认 `f024f404…` 未 N150 实测；生产仍 HTTP、未切。**
- **N150 更早二进制（`1b49cb35…` / `23c6f05e…`）的并发/默认/混合测试（非最新；已清理；最新 `4eee82f6…` 未重复）**：SIMD 并发 2 TTS+2 ASR（TTS 短 1.007s、v00 stream 3.868s、ASR 2s 2.253/4.285s，墙钟 4.286s，VmHWM 2,397.9MB，最低 avail 4,458.0MB）；42s ASR+短 TTS（17.360s / 0.802s，墙钟 17.363s，HWM 3,031.6MB，最低 avail 3,821.2MB）；默认无 SIMD（TTS 短 1.999s / v00 8.031s、ASR 2s 1.546s、42s 32.836s，HWM 3,395.1MB，最低 avail 3,522.1MB）；混合 go TTS+http ASR（TTS 短 0.592s、ASR 2s 0.853s；FunASR 文本 **`开放时间`**）与 http TTS+go ASR（TTS 0.284s、ASR 2s 1.918s；**`开饭时间`**）；均无 OOM/重启/协议 bug。阶段七（`1b49cb35…`）预览历史：TTS `。` 0.506s / v00 1.753s / 流式 1.855s、ASR 0.979/6.141/20.563s、RSS 1.996/2.402/3.122/3.412GB；阶段八（`511a91c9…`）预览历史：TTS `。` 0.472s / v00 1.540s / 流式 1.622s、ASR 0.932/6.308/20.454s、RSS 1.987/2.401/3.118/3.402GB；更早 `2c1af85b…`/`4d9e754c…`（阶段六）与 `8d7e…`/`0c5a…` 历史见 [deploy/README.md](cmd/wyoming-bridge/deploy/README.md) §5.1。**`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（[QA.md](stt/sensevoice/QA.md)）；切 ASR 前仍需生产语料回归。**
- **会话级随机可复现**：新增 `onnx.WithRandomSeed(seed)`，同一 `Session` 的多次 `Run` 可复现；默认（未设置 seed）每次 `Run` 变化；节点自带的 `seed` 属性优先。实现位于 `onnx/random_seed.go` 等，详见“新增 API：WithRandomSeed”。
- **测试与数据生成**：新增 `onnx/random_seed_test.go`、`onnx/random_session_test.go`，`testdata/generate_test_models.py` 新增 `random_session` 用例（生成目录已 gitignore），以及随机算子、`MatMulInteger`、`ConvTranspose` 1-D、`Cast`、`uint8`/`int8` 初始化、Pad 负 padding、Pad `constant_value`、conv1d / ConvTranspose1d / depthwise 快速路径（含 **`internal/ops/conv1d_tap_fastpath_test.go`（新增 5x16/5 行分组、K=1 专用内核、K 3-tap 展开、3 行尾/无 bias/padded/K1、**K=5 展开/bias 广播合并**等）**）、图优化（`internal/optimize/passes_test.go`，含 **`TestFoldConstantsConstantOfShapeAndExp`**：ConstantOfShape 常量形状掩码 + 纯常量 Exp 折叠；**`internal/optimize/noop_cast_test.go`**（`TestEliminateNoopCast`：int64/bool 同型删除、float→int64 保留、未知类型保留、图输出保留、单输入 Concat））、**`internal/ops/pad_parallel_test.go`**（`TestPadParallelMatchesSerial`：并行 vs 串行逐位一致、`UseParallelOps=false` 回退；定向 `-race` 通过）、opset 18 P1（`internal/ops/opset18_semantics_test.go`、`internal/ops/resize18_test.go`、`resize_nearest_test.go`、`scatter_validation_test.go`、**`convtranspose_validate_test.go`（auto_pad/output_shape 校验与实现）**、**`groupnorm_validate_test.go`（GroupNormalization 校验/版本语义/非均匀 scale-bias）**、**`cast_wide_test.go`（Cast 宽整型目标/源与 saturate/uint64 MaxUint64）**、**`bitwise_broadcast_test.go`（BitwiseAnd/Or/Xor 多向广播与 8 整型）**、`split_cast_p1_test.go`、`layernorm_f64_test.go`、`cast_saturate_test.go`、`bitwise_types_test.go`、`analysis` 版本/取值冲突测试）、SIMD 微内核/elementwise（`gemm_simd_avx2_16_test.go`、`activation_simd_amd64_test.go`、`activation_simd_dispatch_test.go`、`binary_simd_dispatch_test.go`）、`matmul_integer_test.go`（含 `ctc_lo` 列块流水/列尾/1 行 SIMD `TestMatMulIntegerSIMDBlockedAndTail`）、`where_fast_test.go`、长音频/VAD/QA（`stt/vad/vad_test.go`、`stt/sensevoice/long_test.go`、`cmd/wyoming-bridge/go_asr_long_test.go`、[QA.md](stt/sensevoice/QA.md)）等单测；`tts/melotts` 前端测试、`stt/sensevoice` 测试与 `cmd/voice-api`、`cmd/wyoming-bridge` 回归测试已加入。**本次更新时验证（2026-12-24 第十二阶段）：默认全量 `MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...` 均 exit 0（STT 默认约 26.53s / SIMD 约 9.25s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。**

### 开发中 / 计划中（尚未完成）

- **N150 生产切换与完整验收（最新预览已完成，未切生产）**：最新 `wyoming-bridge-simd`（SHA `4eee82f6…5defed`；默认 `f024f404…12152f`，本轮未单独 N150 实测）完成 N150 非生产预览（11300/17860 + 独立 settings、`GOMEMLIMIT=3GiB GOMAXPROCS=4`；现网 10300/7860、三服务、settings 未动；预览已停止、端口已释放）。**TTS `。` 0.424s、v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时；上一版 1.432s，约 −8%）、流式 1.446s；ASR 2s 0.903s / 13.6s 5.823s / 42s 19.298s（RTF≈0.43–0.46），文本全匹配、FAILURES 0，仍约实时但慢于 FunASR/sherpa；五语种回归（更早 511a）3/7 相同、4/7 不同，ASR 当前建议 no-go 切生产、TTS no-go 维持**；42s 峰值 3.366GB。**B 方案（折叠 + noop + Pad 并行）本机 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms，短句 137.0ms；N150 v00 1.317s 较上一版 1.432s 约 −8%**。**上一版 `f6fe39b4…`** 完成第十一阶段预览、`02f2df2c…` 完成第十阶段预览、`1ef1d24b…` 完成第九阶段完整 Wyoming、`511a91c9…` 完成五语种回归/混合/回滚准备、`1b49cb35…` 完成并发/默认/混合；**最新 `4eee82f6…` 未重复语料/混合/并发/变体测试**；**第十三阶段 B 扩展失败实验已全部回滚，无新代码/新二进制/无新 N150 预览；最新 N150 仍 `4eee82f6…`（TTS v00 1.317s/RTF≈1.29、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s），生产仍 Python、未切**。未验证：最新默认二进制 `f024f404…` N150 实测、最新二进制并发/混合/语料复测、生产切换/回滚演练、完整单二进制非 WAV 上传、fp32 长音频分段。**下一步：按 go/no-go 建议不切生产；生产仍为 HTTP 后端。**
- **TTS / STT 性能优化**：**B 方案低风险优化已落地（第十二阶段）**：图优化 ConstantOfShape/Exp 折叠 + 同类型 Cast/单输入 Concat 清理 + Pad 并行；本机 v00 完整 **417.6ms**（采样 400/410/431）、`tts-e2e` **424.5ms**（仅 folding 438.6ms；优化前约 450–487ms）、harness **366–413ms**、短句 `。` **137.0ms**、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**；当前 profile 见第十三阶段（B 扩展实测）；旧 profile（TTS 第八阶段）保留为历史。**N150 最新预览（第十二阶段）**：TTS `。` 0.424s、v00 **1.317s**（RTF≈1.29，仍约 1.3x 实时，不要写已实时；上一版 1.432s，约 −8%）、流式 1.446s；ASR 2s **0.903s**（0.452）/13.6s **5.823s**（0.428）/42s **19.298s**（0.459），文本全匹配；**ASR 仍约实时但慢于 FunASR/sherpa；五语种回归（更早 511a）3/7 相同、4/7 不同，当前建议 ASR no-go 切生产；TTS no-go**。**B 方案已到上限（第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；当前 v00 本机 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；剩余仅非 same-shape binary（2.6ms/0.6% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制，6x16 更慢已停）、Pad 并行已落地（154 Pads 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平）；**Pad 并行已落地、K=5/广播合并仅 0–2%**；`GOAMD64=v3`/窄尾/4 行/并行阈值 A/B 无净收益，当前默认最优。ASR 本机 int8 SIMD 2s **0.319/0.336s**、13.6s **1.679s**、分段 **1.825s/2.687GB**（默认 2s 0.604/0.636s、13.6s 3.616s）；剩余 `matmulIntegerSIMD4Uint8` 53.9%/58.4% flat/cum、int8 signed SIMD 未实现、binary/DynamicQuantize 约 5%；**纯 Go 约束下 matmul 内核已接近上限，不再重构 matmul 内核**；`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（Go 与 sherpa 一致，见 [QA.md](stt/sensevoice/QA.md)）。
- **长音频分段生产化**：`stt/vad` + `LongTranscriber` 与 cmd 默认接入已落地；N150 最新预览已验证 2s/13.6s/42s（42s **19.298s**、峰值 **3.366GB**，3× 标准文案逐字一致，无 OOM）；仍需 fp32 长音频分段评估、分段边界质量回归、`GOMEMLIMIT`/MemoryHigh 等资源兜底与生产化；`stt/vad` 不含重采样/混音，`cmd/voice-api` 不重采样。
- **生产切换与回滚**：`cmd/wyoming-bridge` 可构建单二进制（Web UI + Wyoming + 进程内模型），但生产切换/回滚演练、最新二进制并发/更高负载测试与完整单二进制非 WAV 上传尚未验证。**回滚准备**：N150 `/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `/root/n150/work/n150-asr-regression.md` §4.2（未入库；未执行任何 systemctl 改动）。**当前 go/no-go 建议（tts-analysis，第十三阶段维持；B 方案已到上限，B 扩展失败已回滚）：不整体切双 go；TTS no-go（保留现网 Python，等 RTF≈1.0 以内再评估）；ASR 当前建议 no-go 切生产**（五语种回归 `en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 FunASR 3.7–4.4×）；仅若业务强需求去 Python/PyTorch 依赖，以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，并先扩大语料回归/定文本基线。回滚触发条件：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续 <1GB、settings 被修改。当前生产仍为 HTTP 后端，**未切生产、未做生产切换/回滚演练**。
- **SIMD P1 / 完整接线**：P0 + tap 融合 conv1d + 1×1 conv 接入 tap + 5x16/K=1 专用/K 3-tap 展开 + bias 融合/3 行尾 + K=5 展开/bias 广播合并（部分落地）+ 4×16 微内核/elementwise + ASR uint8 SIMD/`ctc_lo` 列块流水/1 行尾部 SIMD/小 M 列切块已优化；**图优化 ConstantOfShape/Exp + 同类型 Cast/单输入 Concat 清理 + Pad 并行已落地（B 方案；本机 v00 完整 417.6ms，N150 v00 1.317s、仍约 1.3x 实时）**；**Pad 并行已落地，不再写未合入**；**第十三阶段 B 扩展 worker 池、K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；B 方案已到上限（当前 v00 本机 385–405ms、短句 138.81ms、默认 v00 3.842s；安全小优化预期 <1–2%）；不做 INT8/量化、不写汇编（用户选 B）**；P1 与完整接线（通用 tiled / `FusedMatMul` 等）待做，最新默认二进制 `f024f404…` 未在 N150 实测；N150 变体 A/B 当前默认最优，不改默认/不为 N150 特化；**PGO 试验未采用**；`GOAMD64=v3` 本机无稳定收益、不改默认。
- **opset 18 P1 剩余项**：f16/bf16/f8、float→int saturate 偏差、`saturate` analysis 版本检查、BitShift 非 uint8、Scatter 类型矩阵、ConvTranspose 普通显式 pads 的 2D `output_padding` `[h,w]`、GroupNorm 非 f32、版本化注册/矩阵等仍待补齐；Cast 宽整型目标/源与 BitwiseAnd/Or/Xor 多向广播已完成（第九批）；ConvTranspose `auto_pad`/`output_shape` 与 GroupNormalization 校验/语义已完成（第八批）；`analysis` 版本/取值 conflict 已补；Cast float→int8/uint8 的 saturate 约定与 float→宽整型偏差已记录（见 [MODEL_SPECIALIZATIONS](docs/MODEL_SPECIALIZATIONS.zh-CN.md)）。
- **最终目标（计划中）**：以纯 Go 运行 MeloTTS TTS 与 SenseVoice STT 并接入 Web / Wyoming；目前仍在推进中，当前 Python/sherpa 生产版更快，且 ASR 五语种回归仍存在差异，尚未达到可直接替代线上服务的程度。

## 功能特性

- **纯 Go** — 可跨任意 `GOOS`/`GOARCH` 交叉编译；默认构建为纯 Go 标量实现
- **最小依赖** — 外部依赖仅 `google.golang.org/protobuf` 与 `golang.org/x/text`（后者仅用于 `tts/melotts` 的 NFC 文本规范化）
- **广泛的算子支持** — 已支持 165 / 198 个（约 83.3%，其中 `MatMulInteger` 为部分支持；按 [Operators.md](Operators.md) 表格统计，截至 2026/12/24）；本 fork 新增 6 个随机算子与 `MatMulInteger` 等
- **可复现随机数** — 新增 `onnx.WithRandomSeed`，同一会话多次运行可复现随机算子结果（默认每次运行变化），详见下文
- **严格 opset / domain 校验** — Session 加载期校验算子/域与 opset 一致性；默认不限制最大 opset（不拒绝 >18 的模型）
- **纯 Go TTS / STT 运行时** — `tts/melotts`（MeloTTS 前端 + 推理）与 `stt/sensevoice`（SenseVoice fbank/LFR/CMVN/CTC + 推理，fp32/int8；长音频经 `stt/vad` + `LongTranscriber` 分段）；模型资产不随仓库分发
- **语音服务接入原型** — `cmd/voice-api`（OpenAI 兼容语音 API）与 `cmd/wyoming-bridge`（默认 HTTP 后端，可选进程内纯 Go 后端）；N150 非生产预览已完成，未切生产、不替代线上
- **SIMD P0 + tap 融合 conv1d + 1×1 conv 接入 tap + 5x16 / K=1 专用内核 / bias 融合 + 3 行尾 / K 3-tap 展开 + 4×16 微内核 / elementwise（可选，实验性）** — float32 GEMM 的 AVX2+FMA 微内核（4×16）；float32 dense stride=1/group=1 conv1d 的 tap 融合内核（不再 im2col/不复制 B panel；权重原布局直接读取），含 1×1 conv 的 `conv1dF32K1TapGemm`（K1 tap 默认 true；行尾 4/2/1 行；4 列窄尾默认 false；`conv1dParallelMinWork=500000`）、TTS 第七阶段 **5x16 融合内核**（含 5x8/5x4，10 YMM 累加器+2B+1A=13 寄存器）、**自适应 5 行分组**（`conv1dTapGroupSize` 默认 5 行，`conv1dTap5RowsEnabled` true；5 行组不足填满 worker 时回退 4 行）、**K=1 专用无内层循环内核**（`conv1dK1Tap5x16/4x16/2x16/1x16` 等，`conv1dK1FastKernelEnabled` true）、**K 循环 3-tap 展开**（K=5/7/11 通用分支，保持 (ic,k) 顺序），以及 **TTS 第八阶段 bias 融合进 24 个 tap/K1 内核**（签名加 bias；累加器从 0、store 前寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear；maxAbs 逐位不变）、**3 行尾内核 3x16/3x8/3x4**、2x16/1x16 与 8 列尾内核 K 循环按 3 展开（3x16 含 K=3 特化）；Pad 并行已在第十二阶段 B 方案落地；binary/小 OC ConvTranspose 并行未做/已停止（非 same-shape binary 实测 <1% 未改）；`GOAMD64=v3` 本机无稳定收益、不改默认；**TTS 第九阶段（部分落地）**：`gemm` 增加 **K=5 展开**（含 2x16/1x16 等既有路径）、**bias 广播 low/high 合并**；保留改动默认启用，maxAbs 仍 3.69921e-6/7.74e-8/7.31e-8；本机复测 455/487/450ms（host 波动，无明确可复现提升）、N150 v00 1.411s（约 −2.3% 含轮次噪声）；**Pad 并行已在第十二阶段 B 方案落地（154 Pads 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平）**；`GOAMD64=v3`/窄尾/4 行/并行阈值 A/B 均无净收益，当前默认最优，不改默认/不为 N150 特化；ConvTranspose1d（GEMM+col2im）、depthwise conv1d（直接内核）、B panel packing 阈值 `M>=128`，以及 Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化；ASR 侧 `MatMulInteger` 的 uint8 AVX2 SIMD（4 行×16 列、普通层 ≤1MB 整块打包、`ctc_lo` 按列块流水 ≤512KB、尾部 1/2/3 行 1 行 SIMD）与纯 Go 小 M 列切块；SIMD 仅 `GOEXPERIMENT=simd` + amd64 + AVX2/FMA 时启用；P1/完整接线待做；**B 方案低风险优化已落地（第十二阶段）：图优化 ConstantOfShape/Exp 折叠 + 同类型 Cast/单输入 Concat 清理 + Pad 并行；本机 v00 完整 417.6ms（采样 400/410/431）/ `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s；maxAbs v00 3.69921e-6 / 短句 7.74162e-8 / `a。` 7.31088e-8，默认 8.769e-6；bit-identical、ORT maxAbs 3.69921e-6；N150 v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时）**；**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；剩余仅非 same-shape binary（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制，6x16 更慢已停）；见 [TTS_GRAPH_ANALYSIS](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)。N150 最新预览 ASR 仍约实时（RTF≈0.45–0.48）但慢于 FunASR/sherpa，TTS v00 仍约 1.4x 实时（RTF≈1.40，不要写已实时），Python/sherpa 更快；ASR 当前建议 no-go 切生产；PGO 试验未采用
- **图优化** — 自动应用 18 个 pass，包括 Conv+BN 融合、LayerNorm/RMSNorm 融合、常量折叠、死节点消除等

## 安装

```bash
go get github.com/Kazuhito00/onnx-purego-interpreter
```

**运行要求：** Go 1.26+（`go.mod` 声明 `go 1.26.1`；**在 N150 上构建/部署 TTS/STT 同样需要 Go 1.26+**）

> [!NOTE]
> 当前 `go.mod` 中的模块路径仍为上游的 `github.com/Kazuhito00/onnx-purego-interpreter`，因此上述安装命令与下方快速开始示例中的 import 路径暂与上游一致。本 fork 的仓库地址为 `github.com/myml/onnx-purego-interpreter`；如果后续切换模块路径，将同步更新安装命令与示例。
>
> `tts/melotts` 与 `stt/sensevoice` 需要额外的模型/词典/音频资产（不随仓库分发），目录结构、许可证与参数见 [tts/melotts/README.md](tts/melotts/README.md) 与 [stt/sensevoice/README.md](stt/sensevoice/README.md)。

## 快速开始

```go
package main

import (
	"fmt"
	"os"

	"github.com/Kazuhito00/onnx-purego-interpreter/onnx"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

func main() {
	modelBytes, err := os.ReadFile("model.onnx")
	if err != nil {
	    panic(err)
	}

	sess, err := onnx.NewSession(modelBytes)
	if err != nil {
	    panic(err)
	}

	input := tensor.NewDense[float32](
		tensor.Shape{1, 3, 224, 224},
		make([]float32, 1*3*224*224),
	)

	outputs, _ := sess.Run(input)

	for name, t := range outputs {
		fmt.Printf("%s: shape=%v\n", name, t.Shape())
	}
}
```

## 使用方式

### 传入输入

```go
// 按位置指定：按图定义顺序自动解析输入名
outputs, err := sess.Run(inputTensor)
outputs, err := sess.Run(images, sizes)

// 按名称指定：使用辅助函数简化写法
outputs, err := sess.RunWithNames(onnx.Input("input_bgr", inputTensor))
outputs, err := sess.RunWithNames(onnx.Inputs("images", images, "sizes", sizes))
outputs, err := sess.RunWithNames(map[string]tensor.Tensor{"input": inputTensor})
```

### 会话选项

```go
sess, err := onnx.NewSessionWithOptions(modelBytes,
	onnx.WithProgressLogger(os.Stdout),                    // 构建/推理进度日志
	onnx.WithDisabledOptimizationPasses("fuse_conv_silu"), // 禁用指定 pass
	onnx.WithKernelConfig(kc),                             // 内核配置
)
```

## API

| 函数 / 方法 | 说明 |
|---|---|
| `onnx.NewSession(onnxBytes)` | 使用默认设置创建会话 |
| `onnx.NewSessionWithOptions(onnxBytes, opts...)` | 带选项创建会话 |
| `onnx.WithRandomSeed(seed)` | 设置会话级随机种子，使同一 `Session` 的多次 `Run` 可复现（本 fork 新增，详见下文） |
| `Session.Run(tensors...)` | 执行推理（按位置传入输入） |
| `Session.RunWithNames(inputs)` | 执行推理（按名称传入输入） |
| `Session.RunDebug(inputs)` | 调试推理（verbose 输出） |
| `Session.InputNames()` | 获取图输入名列表 |
| `Session.Warnings()` | 获取 opset 兼容性警告 |
| `onnx.Input(name, tensor)` | 创建单输入 map |
| `onnx.Inputs(name1, t1, ...)` | 创建多输入 map |
| `onnx.DefaultKernelConfig()` | 创建默认内核配置 |
| `onnx.OptimizationPassNames()` | 获取可用优化 pass 名称列表 |
| `tensor.NewDense[T](shape, data)` | 创建带类型的张量 |

> [!CAUTION]
> `Session.Run` / `RunWithNames` **不是 goroutine 安全的**。<br>
> 会话会在多次运行之间复用内部 arena。如需并发推理，请为每个并发推理分别创建会话。

### 会话选项列表

| 选项 | 说明 |
|---|---|
| `WithProgressLogger(w)` | 启用构建/推理进度日志 |
| `WithObserver(obs)` | 接入构建/推理事件的 Observer |
| `WithNoOptimization()` | 禁用全部图优化 |
| `WithDisabledOptimizationPasses(names...)` | 仅禁用指定的 pass |
| `WithOnlyOptimizationPasses(names...)` | 仅启用指定的 pass（其余全部禁用） |
| `WithKernelConfig(kc)` | 设置内核级优化 |
| `WithRandomSeed(seed)` | 设置会话级随机种子（本 fork 新增，详见“新增 API：WithRandomSeed”） |

## 新增 API：WithRandomSeed

本 fork 新增会话级随机种子选项，用于让随机算子（`RandomNormal` / `RandomNormalLike` / `RandomUniform` / `RandomUniformLike` / `Bernoulli` / `Multinomial`）的结果可复现。

```go
sess, err := onnx.NewSessionWithOptions(modelBytes,
    onnx.WithRandomSeed(42),
)
```

行为说明（均有对应测试覆盖，见“测试与数据生成（含 random 模型）”）：

| 场景 | 行为 |
|---|---|
| 设置 `WithRandomSeed(seed)` | 同一 `Session` 的多次 `Run` 结果逐位可复现；`RunDebug` 路径同样遵守固定种子 |
| 未设置 `WithRandomSeed` | 每个 `Session` 使用独立的随机基种子；每次 `Run` 会推进派生种子，因此无节点 `seed` 的随机节点每次 `Run` 结果都会变化 |
| 节点自带 `seed` 属性 | 优先于会话级派生种子；其输出不随会话 seed 或 `Run` 变化 |
| 同一次运行中的多个无 `seed` 节点 | 按节点序号派生不同种子，不共用同一条随机流（同一 `Run` 中输出互不相同） |
| 不同会话 seed | 会改变无 `seed` 节点的结果，但不影响模型自带 `seed` 的节点 |

实现位置：`onnx/random_seed.go`（会话随机上下文与种子派生）、`onnx/options.go`（`WithRandomSeed` 选项）、`onnx/engine.go`（会话构造与运行接入）。会话随机数不依赖进程级全局 RNG；默认基种子来自 `crypto/rand`。引擎在每次执行前只为无 `seed` 的随机节点生成带内部种子属性的节点副本，不会写回原始模型 IR。

> [!NOTE]
> 随机数序列由本仓库的 Go 实现生成，**不要求与 ONNX Runtime 逐位一致**；`WithRandomSeed` 只保证本实现内部的可复现性。

## 新增算子与行为变更

本 fork 为支持 opset 18 目标模型（MeloTTS / SenseVoice）新增或扩展了以下能力；完整算子状态见 [Operators.md](Operators.md)。

### 新增随机算子（6 个）

| 算子 | 支持类型（当前实现） | 说明 |
|---|---|---|
| `RandomNormal` | 输出 f32 / f64 | `shape`、`mean`、`scale`、`dtype`、`seed` |
| `RandomNormalLike` | 输出 f32 / f64 | 输出形状跟随输入；`mean`、`scale`、`dtype`、`seed`；MeloTTS VITS 所需 |
| `RandomUniform` | 输出 f32 / f64 | `shape`、`low`、`high`、`dtype`、`seed` |
| `RandomUniformLike` | 输出 f32 / f64 | 输出形状跟随输入；`low`、`high`、`dtype`、`seed` |
| `Bernoulli` | 概率输入 f32 / f64；输出 f32 / f64 / i32 / i64 / u8 / bool | 输出 0/1；`dtype` 未指定时跟随输入类型；`seed` |
| `Multinomial` | 概率输入 f32 / f64（2-D）；输出 i32 / i64 | `sample_size`、`dtype`、`seed`；输出形状 `[batch, sample_size]` |

- 实现文件：`internal/ops/random.go`，注册于 `internal/ops/opset.go` 的 `RegisterAll`。
- 单元测试：`internal/ops/random_test.go`；会话级随机种子行为由 `onnx/random_seed_test.go`、`onnx/random_session_test.go` 覆盖。
- 随机算子不与 ONNX Runtime 做逐元素数值对比，因此 `Operators.md` 中其 `Test` 列留空；`testdata/generate_test_models.py` 的 `random_session` 用例只生成模型，用于 Go 测试的会话随机性验证。

### `MatMulInteger`（部分支持）

- 用途：SenseVoice INT8 模型中的整数矩阵乘。已注册于 `internal/ops/opset.go`，实现位于 `internal/ops/matmul_integer.go`。
- 当前支持：`A` 为 rank ≥ 2 的 N-D、`B` 为 2-D，`A`/`B` 同为 `uint8` 或同为 `int8`；可选输入 `a_zero_point` / `b_zero_point` 为标量（`uint8` / `int8`）；输出为 `int32`。
- 当前限制：**N-D `B` 广播与逐通道（非标量）零点尚未完整支持**；传入非标量零点会返回明确错误。这些属于后续 opset 完整性工作的补充范围。
- 优化实现：纯 Go 快速路径（int32 累加、去掉逐元素减 bZP、4 行共享 B、4 路展开、按 4 行任务组并行、小 M 列切块）；**uint8 AVX2 SIMD**（`GOEXPERIMENT=simd && amd64`；4 行×16 列、`Uint16x16.Mul` + 2×`Uint32x8` 累加；普通层整块打包上限 **1MB**；**`ctc_lo` 等大 B 按列块流水打包**（每块 ≤512KB、pool 复用、不分配 12.8MB、每块打包一次、所有行组复用；末尾 15 列纯 Go 补齐）；**尾部 1/2/3 行用 1 行 SIMD 内核 `matmulIntegerSIMD1Uint8`**；**int8 signed 仍纯 Go**；默认/非 SIMD 回退见 `internal/ops/matmul_integer_simd_fallback.go`，实现见 `internal/ops/matmul_integer_simd_amd64.go`）。`binaryOp`/Cast 分配优化未改（上限约 3–5%，风险/收益不划算）。
- 单元测试：`internal/ops/matmul_integer_test.go`（形状/类型/错误路径、`TestMatMulIntegerSmallMTiledAndSIMD`、`TestMatMulIntegerTiledSIMDConfigParallel`、`TestMatMulIntegerSIMDBlockedAndTail` 等覆盖 `ctc_lo` 列块流水/列尾/1 行 SIMD）；暂无 Python ORT 对比用例，`Operators.md` 中 `Test` 列留空。

### `ConvTranspose` 支持 1-D

- 在既有 2-D 转置卷积基础上，新增 1-D 转置卷积（3-D 输入与权重），支持 `strides`、`pads`、`dilations`、`group`、`output_padding`、`bias` 及可选 `output_shape`，用于 MeloTTS / VITS 的波形上采样。
- 实现位于 `internal/ops/conv.go`（`convTranspose1d` 及按输入维度分派）；单元测试 `internal/ops/conv_transpose_1d_test.go`。
- 说明：现有 Python ORT 对比用例覆盖 2-D；1-D 路径目前由 Go 单元测试覆盖。

### `Cast` 类型补齐

- 支持目标类型：`FLOAT`、`DOUBLE`、`INT8`、`INT32`、`INT64`、`BOOL`、`UINT8`；运行时 bool 以 `uint8` 表示。
- 本次补齐：`bool`（u8）与 `uint8` 源到 `INT32`、`INT64`、`DOUBLE` 的转换，以及 `INT32`、`DOUBLE` 源到 `BOOL` 的转换；第三批新增 `UINT8` 目标、`float64 → int8`、bool 源归一化；用于 MeloTTS flow 子图中掩码转索引等路径。
- **越界语义（第五批修正）**：**int→int 按 ONNX/ORT 截断回绕**（v13/v18/v19 均如此，`saturate` 不影响 int→int）；**float→int8/uint8 保留项目既有 `saturate` 夹取**（与 ORT 的 float→int 回绕不同；`float→INT32` 也保留既有夹取；作为已记录的项目约定/偏差写入 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)，目标模型不受影响）。
- 已知缺口：`f16` / `bf16` / `uint16` 等仍待补齐。
- 实现位于 `internal/ops/unary.go`；单元测试 `internal/ops/cast_bool_test.go`、`internal/ops/cast_saturate_test.go`（`TestCastIntegerWrapsAndFloatSaturates`），既有 `Cast` 对比用例仍保留。

### Bitwise 整型扩展（第六批）

- `BitwiseAnd` / `BitwiseOr` / `BitwiseXor` / `BitwiseNot` 支持全部 8 个整型：int8、int16、int32、int64、uint8、uint16、uint32、uint64；浮点类型报错、操作数类型不匹配明确报错。
- **Bitwise 广播仍未实现**；`BitShift` 仍仅支持 uint8。
- 实现位于 `internal/ops/bitwise.go`；测试 `internal/ops/bitwise_types_test.go`（`TestBitwiseTypeMatrix`，含负数补码语义）。

### 初始化（materialize）对 `uint8` / `int8` 标量的支持

- ONNX 允许把 `uint8` / `int8` 标量（如量化模型的 `zero_point`）存放在 `int32_data` 中；`internal/materialize/materialize.go` 现已显式转换这类初始化器（此前不会读取 `int32_data`，导致这类标量初始化器无法被正确还原）。
- 单元测试：`internal/materialize/uint8_scalar_test.go`。

### 修复：Pad 负 padding（裁剪）

- 问题：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 之前会把负 pads 直接用于输出索引计算，导致切片下溢 panic；MeloTTS 极短文本 `。`（L=3）与 `a。`（L=5）会触发。
- 修复：逐维拆分正 padding 与负裁剪（裁剪起点 / 有效长度 / 裁剪后起点），通过坐标映射从裁剪后的源坐标取值，并支持裁剪 + 正 padding 的组合；实现位于 `internal/ops/slice_pad_tile.go`。
- 回归测试：新增 `internal/ops/pad_negative_test.go`（1-D / 2-D 裁剪、裁剪 + padding）。
- 该修复也是 TTS 极短文本端到端验证（`。`、`a。`）的前置条件，见“纯 Go TTS / STT 包”。

### opset 18 P1 语义（已落地，九批）

- **第一批（opset 18 P1 五项）**：
  - `Pad`：支持 opset 18 的 `axes` 输入（第 4 个输入，指定 padding 作用轴；旧版本忽略）；负 padding（裁剪）仍支持。
  - `Reduce*`（10 个）：支持 `noop_with_empty_axes`，并按 opset 18 的 axes 来源优先级处理（axes 输入优先于属性）。
  - `Reshape`：支持 `allowzero`（opset 14+；`allowzero=1` 时 0 作为显式零维，0 与 -1 同用时保留 -1 为未知维；旧版本忽略）。
  - `Split`：支持 opset 18 的 `num_outputs`。
  - `LayerNormalization`：支持多输出 `Mean` / `InvStdDev`；`stash_type != 1` 明确报错。
- **第三批**：
  - `Resize` 18：`axes` 属性、`keep_aspect_ratio_policy`（`stretch` / `not_larger` / `not_smaller`）、`antialias`（`linear` / `cubic`）、非 4D 可分离插值、v10/11/17/18 版本边界、未支持模式显式报错。
  - `Split`：`split` 输入校验与 `num_outputs` 互斥。
  - `Cast`：新增 `UINT8` 目标、`float64 → int8`、bool 源归一化。
- **第四批**：
  - `Resize`：`exclude_outside=1`（v11+；与 `axes` / `antialias` / `keep_aspect_ratio_policy` / coordinate modes 组合，数值对齐 ORT；v10 忽略）。
  - `Split`：`num_outputs > axis size` 按 ONNX reference 处理（末尾 0 块；v17 旧路径不变）+ analysis `inferSplit` 输出形状校验。
  - `LayerNormalization`：f64 输入（单/多输出；`Mean` / `InvStdDev` 的 `stash_type=1` 输出为 float32；`stash_type!=1` 多输出仍报错）。
- **第五批**：
  - `Resize`：`tf_crop_and_resize` + `roi`（v11+；v10 报错；roi 支持 f32/f64；`extrapolation_value`；与 axes / keep_aspect_ratio_policy / antialias / exclude_outside 等组合，常规组合数值对齐 ORT；越界按 ONNX 参考，测试注释记录 ORT 对部分 extrapolation 组合有差异）。
  - `Pad`：`constant_value` 支持 f32/f64/int32/int64/uint8/int8 并保持 dtype（int64 大值/float64 精度不丢）；可与 opset 18 `axes` 组合。
  - `Cast`：**修正为 ONNX/ORT 语义**——int→int 按截断回绕（v13/v18/v19 均如此，`saturate` 不影响 int→int）；**float→int8/uint8 保留项目既有 `saturate` 夹取**（与 ORT 的 float→int 回绕不同；作为已记录的项目约定/偏差写入 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)，目标模型不受影响）。
- **第六批**：
  - `Resize`：**`half_pixel_symmetric`**（Resize-19；v18 及更早显式版本报错，analysis 为版本冲突；与 stretch / keep_aspect_ratio / scales / axes / nearest / linear / cubic / antialias / exclude_outside / tf_crop 组合，数值对齐 ORT/Reference；`half_pixel_symmetric` 不再产生 warning）。
  - `BitwiseAnd` / `BitwiseOr` / `BitwiseXor` / `BitwiseNot`：**扩展全部 8 个整型**（int8/int16/int32/int64/uint8/uint16/uint32/uint64）；浮点类型报错、操作数类型不匹配明确报错；**Bitwise 广播仍未实现、`BitShift` 仍仅 uint8**。
- **第七批**：
  - `Resize` nearest_mode tie 规则修正：`round_prefer_floor` 默认 frac==0.5 取小、`round_prefer_ceil` 取大、`floor`/`ceil`、未知模式报错；Resize-10 无 `nearest_mode`、nearest 等价 floor/asymmetric、忽略 v10 `nearest_mode` 属性。
  - `Upsample-9` 共享路径改 asymmetric+floor（scale=2 不变、小数 scale 更正确）。
  - `ScatterElements`/`ScatterND` reduction 版本/取值校验：v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错。
  - `ScatterElements` 支持 int32/int64 indices、负索引、越界/rank/axis/updates shape/dtype 校验；`ScatterND` 接 reduction 校验；analysis 增加版本/取值 conflict 用例。
- **第八批**：
  - `ConvTranspose` `auto_pad` / `output_shape` 校验/实现（新 `internal/ops/convtranspose_validate.go`，`opConvTranspose` 入口调用校验；`NOTSET`/`SAME_UPPER`/`SAME_LOWER`/`VALID`、与 pads 冲突报错、`VALID+output_shape` 报错、SAME 公式含 `output_padding`/`output_shape`、`output_shape` 反推 pads 并忽略显式 pads、不可达/长度/非正报错；analysis conflict；已知普通显式 pads 的 2D `output_padding` `[h,w]` `normalizePads` 解释问题仍列剩余，未改性能路径）。
  - `GroupNormalization` 校验与语义修正（`internal/ops/groupnorm_validate.go`、`norm_extra.go`；X/scale/bias f32、三输入、`num_groups>0` 且整除 C、scale/bias 形状一致；v18–20 `[num_groups]`、v21+ `[C]`、未知版本兼容；`stash_type` v<21 携带报错、v21+ 仅 1；**修正 `[num_groups]` 按组展开到 `[C]` 后再算，非均匀 scale/bias 对齐 ORT**）。
- **第九批**：
  - `Cast` 宽整型目标 `uint16`/`int16`/`uint32`/`uint64`（`internal/ops/cast_wide.go` + `unary.go`）；新增整型源 `int16`/`uint16`/`uint32`/`uint64` 接入既有目标；int→int 截断回绕；float→宽整型保留 saturate 偏差、`uint64 >= 2^64` 特判 `MaxUint64`；`CastLike` 自动支持；f16/bf16 仍显式错误。
  - `BitwiseAnd`/`BitwiseOr`/`BitwiseXor` 多向广播（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 个整型全测；`BitwiseNot` 逐元素）。
- `analysis` 中对应 warning 已移除；Resize 等剩余 warning 见剩余项。
- 测试：`internal/ops/opset18_semantics_test.go`、`internal/analysis/reshape_allowzero_test.go`、`internal/ops/resize18_test.go`（含 `TestResizeHalfPixelSymmetricOpset19`）、`internal/ops/resize_nearest_test.go`、`internal/ops/scatter_validation_test.go`、`internal/ops/convtranspose_validate_test.go`、`internal/ops/groupnorm_validate_test.go`、`internal/ops/cast_wide_test.go`、`internal/ops/bitwise_broadcast_test.go`、`internal/ops/split_cast_p1_test.go`、`internal/ops/layernorm_f64_test.go`、`internal/ops/cast_saturate_test.go`、`internal/ops/pad_constant_test.go`、`internal/ops/bitwise_types_test.go`、analysis 版本/取值冲突测试。
- 剩余 P1：f16/bf16/f8、float→int saturate 偏差、`saturate` analysis 版本检查、BitShift 非 uint8、Scatter 类型矩阵、ConvTranspose 普通显式 pads 的 2D `output_padding` `[h,w]`、GroupNorm 非 f32、版本化注册/矩阵等。

## 纯 Go TTS / STT 包

本 fork 新增两个纯 Go 运行时包，不依赖 cgo、Python、OpenFST C++、jieba / BERT 或 SentencePiece；模型权重与词典等资产不随仓库分发，需要从外部模型目录加载。

### `tts/melotts`：MeloTTS 文本前端 + 推理

完整说明、选项与性能数据见 [tts/melotts/README.md](tts/melotts/README.md)。

- 内容：MeloTTS 文本前端（NFC、规则 FST、lexicon、切句、AddBlank）+ ONNX 推理 + 后处理（`ScaleSilence`）+ 句级流式。
- 默认参数（与 N150 当前 MeloTTS / sherpa-onnx 配置对齐）：规则 FST 顺序 `date` → `number` → `phone` → `new_heteronym`；`noise_scale=0.667`、`noise_scale_w=0.8`；`length_scale=1.0`；`silence_scale=0.2`；`sid=1`。
- 公开 API：`melotts.New`、`melotts.NewFrontend`、`(*Frontend).Tokenize`、`(*Synthesizer).Tokenize`、`(*Synthesizer).Synthesize`、`(*Synthesizer).SynthesizeStream`。

最小示例：

```go
package main

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

func main() {
	synth, err := melotts.New("/path/to/vits-melo-tts-zh_en")
	if err != nil {
		panic(err)
	}

	res, err := synth.Synthesize("你好，世界。")
	if err != nil {
		panic(err)
	}
	// res.Samples 为 44100Hz 单声道 float32（约 [-1,1]），默认已做 silence_scale=0.2。
	fmt.Println(res.SampleRate, len(res.Samples))
}
```

- 固定随机性：`melotts.New(modelDir, melotts.WithSessionOptions(onnx.WithRandomSeed(42)))`；零噪声对比：`synth.Synthesize(text, melotts.WithSynthNoise(0, 0), melotts.WithSynthSilenceScale(1.0))`。句级流式见 `SynthesizeStream` 与包内 README。
- 前端验证：20 条单句的 x/tones 与 sherpa-onnx 逐元素一致；8 条多句前端一致；14 条文本 × 7 种规则组合 FST 与 kaldifst 逐字节一致（98/98）；300 条随机 FST 语料 300/300。包内前端测试需设置 `MELOTTS_MODEL_DIR`（未设置时 Skip）；模型 smoke test 需额外设置 `MELOTTS_E2E=1`（默认 Skip）。

端到端验证（零噪声，本机 4 vCPU；外部验证，不是仓库自动测试）：

| 文本 | 样本数 | 优化前 | 阶段一默认 / SIMD | 阶段二默认 / SIMD | 阶段五默认 / SIMD | 阶段六（tap）默认 / SIMD | 阶段七（5x16/K1）默认 / SIMD | 阶段八（bias/3 行尾）默认 / SIMD | 当前默认 | 当前 SIMD（完整 / 多次） | 与 ORT 参考（maxAbs） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `。` | 11264 | 11.7s | 1.50s / 0.70s | 1.14s / 0.346s | 1.158s / 0.273s | 1.01–1.15s / 200–217ms | —（默认未单列）/ 186.5–196.4ms | 1.039–1.124s / 176.6ms | **1.068–1.070s** | **157.8ms（完整；多次 149–166ms）** | 7.74e-8 |
| `a。` | 13312 | 13.8s | 1.61s / 0.79s | 1.24s / 0.346s | 1.272s / 0.279s | 1.09–1.37s / 202–205ms | 1.227–1.247s / 187.3–215.2ms | 1.171–1.357s / 184.4ms | **1.214–1.252s** | **168.7ms** | 7.31e-8 |
| `你好世界。`（v00） | 45056 | 约 47.3–47.4s | 5.29s / 2.44s | 3.81s / 0.977s | 3.745s / 0.750s | 3.82–4.00s / 541–560ms | 3.53–3.76s / 564–584ms | 3.80–3.99s / 515ms | **3.73–3.99s** | **450.0ms（完整；多次 436–483ms）** | 默认 8.77e-6 / SIMD 3.69921e-6 |

> 说明：阶段一为 conv1d im2col+GEMM；阶段二为 `ConvTranspose1d` GEMM+col2im 与 depthwise conv1d 直接内核；阶段五为 4×16 AVX2+FMA GEMM 微内核、B panel packing 阈值 `M>=128`、Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化；阶段六为 **TTS 第五阶段 tap 融合 conv1d**；阶段七为 **TTS 第六阶段（项目第七阶段）1×1 conv 接入 tap**；阶段八为 **TTS 第七阶段（项目第八阶段）5x16 融合内核 / K=1 专用无内层循环内核 / K 循环 3-tap 展开**；阶段九为 **TTS 第八阶段（项目第九阶段）bias 融合 + 3 行尾 + K 3 展开**；阶段十为 **TTS 第九阶段（部分落地）K=5 展开 + bias 广播 low/high 合并；第十一阶段图优化 ConstantOfShape/Exp 常量折叠；第十二阶段 B 方案同类型 Cast/单输入 Concat 清理 + Pad 并行**；**第十三阶段 B 扩展实测未保留（worker 池、K=11/7 全展开均未达保留阈值、已全部回滚；无新代码/新二进制；HEAD `a57ed14`；B 方案已到上限）**。表内 `当前默认/当前 SIMD` 是 TTS 第八阶段完整实测（旧基准）；**B 方案（第十二阶段）** v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms；仅 folding 438.6ms；harness 366–413ms）、短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；**B 扩展实测基线（第十三阶段；无代码变更，差异为 host 波动）**：v00 **385–405ms**（完整日志 **403.16ms**）、短句 **138.81ms**、`a。` **156.41ms**；默认 v00 **3.842s**；maxAbs 始终 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**（默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8）；与优化前 Go **bit-identical**（maxAbs old-vs-new=0）、与 ORT maxAbs 仍 **3.69921e-6**。**TTS 图静态扫描约 303 个同类型 Cast、1 个单输入 Concat，实际删除数量未单独统计（不要写“删了 303 个”为实测）**；**Pad 并行**：TTS 154 个 Pad v00 串行 18.22ms → 并行 9.68ms，ABBA v00 中位 411.6→400.3ms（约 −2.7%），短句持平。**N150 最新仍是 `4eee82f6…`（无新预览）**：TTS `。` 0.424s、v00 **1.317s**（RTF≈1.29，仍约 1.3x 实时，不要写已实时；上一版 1.432s，约 −8%）、流式 1.446s；ASR 0.903/5.823/19.298s；未切生产。**B 方案已到上限**：当前 profile（B 扩展实测）wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78% flat/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；旧 profile（TTS 第八阶段）保留为历史。剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；约束下继续安全小优化预期 **<1–2%**；已排除/无收益：worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。**图分析归档** [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、K11+7+3 91.2%、唯一 2x 路径为 INT8 W8A8、质量风险高）。包内提供门控 smoke test：`MELOTTS_E2E=1` 时 `TestSynthesizeShortTextSmoke` 合成 `。` 并校验 11264 样本（默认 Skip）。

- **性能风险**：**B 方案（第十二阶段，已落地）**本机 v00 完整 `417.6ms`（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；harness 366–413ms）、短句 `。` `137.0ms`、`a。` `163.7ms`；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 3.69921e-6 / 短句 7.74162e-8 / `a。` 7.31088e-8，默认 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 3.69921e-6。**第十三阶段 B 扩展实测（未保留；无新代码/新二进制；HEAD `a57ed14`）**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变；**worker 池未达保留阈值**（ABBA v00 中位 384.9→392.2ms，慢约 1.9%；完整日志 403.16→419.31ms 未更快；短句中位 142.2→136.1ms 含 201.9ms 离群）与 **K=11/7 全展开**（微基准 0.5–2.5%，整体 v00 预计 <1%，icache 压力）均未采用、已全部回滚；**B 方案已到上限**（剩余安全小优化预期 **<1–2%**；不做 INT8/量化、不写汇编，用户选 B）。**N150 最新仍是 `4eee82f6…`（无新预览）**：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%）、流式 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），文本全匹配；**ASR 当前建议 no-go 切生产、TTS no-go 维持**；生产仍 Python、未切。**同模型现网对比**：Python TTS `。` 0.179s、v00 **0.696s（RTF≈0.68）**；Go 最新 0.424/1.317s 仍慢于 Python；不是不同模型。`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（Go 与 sherpa 一致，详见 [QA.md](stt/sensevoice/QA.md)）。**N150 TTS 变体 A/B/C/D/E**：当前默认仍最好/并列最好；A +0.8%、B +6.3%、C +0.2%、D +2.2%、E +1.3%（v00）；B 慢 6.3%，D 无稳定收益；不改默认/不为 N150 特化。**B 方案已到上限**；当前 profile（B 扩展实测）wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78% flat/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；旧 profile（TTS 第八阶段）保留为历史。**v00 仍约 1.3x 实时（RTF≈1.29，不要写已实时）；仍不能宣称可替代线上服务。**

### `stt/sensevoice`：SenseVoice 纯 Go STT

完整说明见 [stt/sensevoice/README.md](stt/sensevoice/README.md)；性能、内存与 N150 约束见 [stt/sensevoice/PERF.md](stt/sensevoice/PERF.md)；QA/参照核对见 [stt/sensevoice/QA.md](stt/sensevoice/QA.md)。

- 内容：16 kHz 单声道 PCM → 纯 Go fbank（Kaldi 风格 80 维）→ LFR(7,6) + CMVN（560 维）→ ONNX 推理（fp32 / int8）→ CTC 贪心解码 → 文本 + 语言/情绪/事件。
- 默认：`Model="auto"`（优先 fp32，其次 int8）、`Language="auto"`、`ITN=false`（无标点，与现网 FunASR 默认对齐）；`ITN=true` 可按次开启标点/数字规范化。int8 体积更小但可能存在精度差异（如英文 `gold` → `code`），需按场景回归。
- 公开 API：`sensevoice.New`、`(*Recognizer).Transcribe`、`(*Recognizer).TranscribeInt16`（另有 `ModelPath`、`ModelFormat`、`Metadata`、`DefaultTranscribeOptions`）。

最小示例：

```go
package main

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/stt/sensevoice"
)

func main() {
	r, err := sensevoice.New("/path/to/sense-voice", sensevoice.Options{
		Model:    "auto", // 默认：优先 fp32，其次 int8
		Language: "auto", // 默认：自动语种
		ITN:      false,  // 默认：无标点，与现网 FunASR 默认对齐
	})
	if err != nil {
		panic(err)
	}

	var pcm []float32 // 占位：16 kHz 单声道 float32 PCM（约 [-1,1]）；16-bit PCM 可用 TranscribeInt16
	res, err := r.Transcribe(pcm)
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Text, res.Language)
}
```

- 已验证：fbank/LFR/CMVN/CTC 全部为纯 Go，fp32 与 int8 均可推理；已用 2 s / 5.6 s 等向量与 ORT 对照。默认 `Language=auto`、`ITN=false` 与现网 FunASR 对齐（`ITN=true` 为按次覆盖）。

#### ASR QA / 五语种回归 / 参照核对（已落地，详见 [QA.md](stt/sensevoice/QA.md)；回归记录 `n150-asr-regression.md` 未入库）

- **文本差异归因已核实**：N150 生产 `/opt/tts/bin/python` 的 sherpa-onnx 2.0.4（C++/ORT，4 线程）用同一 `/opt/asr-go/models/sensevoice/model.int8.onnx` + tokens：`zh_2s.wav` → **`开饭时间`**、13.6s → 标准 66 rune，与 Go 一致；本机 Go fp32 对 2s 也 `开饭时间`。**`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug；Go 与 sherpa C++ 文本一致，不要据此修改 Go 前端**。
- **N150 五语种回归（更早 `511a91c9…`；非最新 `4eee82f6…`；tts-analysis）**：7 个 WAV（`zh/en/ja/ko/yue` + `zh_2s`/`zh_13_6s`，上传到 `/tmp/asr-regression/`，未覆盖模型目录），FunASR HTTP 8001 vs 纯 Go 混合预览 `http TTS + go ASR`；**3/7 相同、4/7 不同**：`zh.wav` 两者均 `开饭时间早上九点至下午五点`（同）；`en.wav` FunASR `gold` vs Go int8 `code`（int8 退化，明确差异）；`ja.wav` 有差异（此前 fp32/Go 同样差异）；`ko.wav` FunASR 词内空格异常 vs Go 正常；`yue.wav` 同；`zh_2s.wav` FunASR `开放时间` vs Go `开饭时间`（FunASR PyTorch vs sherpa ONNX 管线差异）；`zh_13_6s.wav` 同（66 字）。耗时：FunASR 0.262–1.517s、Go 1.026–5.662s（Go 稳态慢 3.7–4.4×；FunASR 服务已运行、非真正冷启动；Go 首次 1.058s/warm 1.026s）；**不是 CER/WER 评测，样本仅 7 条，不能推断整体质量**。混合：`http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）、VmHWM 2,975.1MB / 最低 avail 3,890.5MB（含 13.6s Go ASR）；`go TTS + http ASR` TTS 短 0.558s / v00 1.624s、ASR 0.492s（`开放时间`）、HWM 1,152.9MB / avail 5,712.2MB；两方向可用、无 OOM/重启。回滚备份：`/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `n150-asr-regression.md` §4.2（未入库；未执行任何 systemctl 改动）。**最新 `02f2df2c…` 未重复语料/混合/并发/变体测试；最新默认 `98a5e5c4…` 未 N150 实测；生产仍 HTTP、未切。**
- **性能参照**：sherpa C++ N150 4 线程 2s **0.144–0.154s**、13.6s **0.889–0.970s**；Go 最新 2s **0.903–0.979s**（本轮 0.903s）、13.6s **5.823s**（本轮；此前 6.104–6.308s），仍明显慢于 sherpa（此前约 6–6.6×；倍率随轮次/热态波动）。剩余差距来自 Go uint8 AVX2 4 行×16 列内核 vs C++ VNNI/缓存分块（N150 支持 AVX-VNNI，但 Go 1.26 `archsimd` 无可用的 uint8×int8 VNNI 封装；纯 Go 约束下已接近上限，**不再重构 matmul 内核**）。
- **本机 QA**：`test_wavs` 5 个样本 fp32/int8 文本一致（en 已知 `gold`→`code`）；原始 `Recognizer` 对 2s 数字静音输出 `그`（三路一致），`LongTranscriber` 静音返回空文本；42s 分段本地 5 段/198 rune、VmHWM **2,975.8MB**、5.490s（宿主有 TTS 干扰，仅参照）；N150 2s/13.6s/42s 文本全匹配。
- **建议**：ASR **当前建议 no-go 切生产**（五语种回归 `en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 3.7–4.4×）；仅若业务强需求去 Python/PyTorch 依赖，以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，并先扩大语料回归/定文本基线；TTS no-go；不整体切双 go。

#### 长音频（`stt/vad` + `LongTranscriber`，已落地）

- `stt/vad`：纯 Go Silero VAD v5（2.2 MB 模型；每帧概率与 ORT 一致）+ 自适应 RMS 能量回退。默认 `MaxSegmentSeconds=10`（允许 2–15）、`VADThreshold=0.5`、`MergeGapSeconds=1.0`、`PadSeconds=0.25`；短音频（≤10 s）原样单段、不跑 VAD；`Disabled` / 服务 `-vad=false` 可关闭；长静音跳过、无 overlap。模型不在仓库，需放到 `<sensevoice-dir>/vad/silero_vad.onnx`（MIT，2.2 MB），自动发现 `<sensevoice-dir>/vad` 或父目录 `vad/`。完整说明见 [stt/vad/README.md](stt/vad/README.md)。
- `stt/sensevoice` 长音频 API：`NewLongTranscriber(rec, vad.Config)` → `LongTranscriber.Transcribe` / `TranscribeInt16`，返回 `LongResult{Result, Segments, Segmented}`。短音频（≤10 s）或关闭分段时结果与直接 `Transcribe` 完全一致；长文本智能拼接、`Tokens` 顺序拼接、时间戳为段起点 + 段内偏移（边界精度约 60 ms）；纯静音长音频返回空文本且不调用 ASR。
- `cmd/voice-api`：`-vad`（默认 true）、`-vad-model`、`-vad-max-seconds`（默认 10，范围 2–15）；自动发现 `<sensevoice-dir>/vad` 或父目录；显式 VAD 路径不存在启动报错；找不到则能量回退。
- `cmd/wyoming-bridge`：`-asr-vad`（默认 true）、`-vad-model`、`-vad-max-seconds`（默认 10）；go ASR 走 `LongTranscriber`；显式 VAD 路径不存在默认回退能量并记日志；HTTP 默认路径未变。
- **实测（本机 int8，串行；ASR 第四阶段）**：SIMD 构建 2s **0.319/0.336s**（RTF 0.160/0.168；默认 0.604/0.636s）、13.6s 整段 **1.679s**（RTF≈0.123；默认 3.616s）；13.6s VAD 分段 SIMD **1.825s / 2.687GB**，文本 `开饭时间` / 66 rune 逐字一致；VmHWM after_13s **3,225,300kB**（≤阶段六）、after_2s **1,400,900kB**、after_load **967,196kB**；TotalAlloc 同量级；相对阶段六 SIMD 再降 8–12%。优化：`MatMulInteger` int32 累加、去掉逐元素减 bZP、4 行共享 B、4 路展开、按 4 行任务组并行（KernelConfig 尊重 `UseParallelOps` / `MaxThreads`）；**uint8 AVX2 256-bit SIMD**（`GOEXPERIMENT=simd && amd64`；4 行×16 列、`Uint16x16.Mul` + 2×`Uint32x8` 累加；普通层整块打包上限 **1MB**；**`ctc_lo` 等大 B 按列块流水打包**：每块 ≤512KB，pool 复用，不分配 12.8MB，每块打包一次、所有行组复用，末尾 15 列纯 Go 补齐；**尾部 1/2/3 行用 1 行 SIMD `matmulIntegerSIMD1Uint8`**；int8 signed 仍纯 Go；默认/非 SIMD fallback 文件）；**纯 Go 小 M 列切块**（默认构建也生效，2s M=37 减少尾延迟）；`Where` 标量/广播快速路径（里程表增量索引）。`binaryOp`/Cast 分配优化**未改**（上限约 3–5%，风险/收益不划算）。最新 42s 本机数据与完整性能记录见 [PERF.md](stt/sensevoice/PERF.md)。剩余瓶颈：`matmulIntegerSIMD4Uint8` 53.9% flat / 58.4% cum（已含 `ctc_lo`）；尾部/纯 Go 4 行已从 top 消失；int8 signed SIMD 未实现、binary/DynamicQuantize 各约 5%；**建议到此收尾**。
- **已知风险**：分段边界可能带来个别词/空格差异；**N150 五语种回归 3/7 相同、4/7 不同（`en gold→code`、`ja/ko/zh_2s` 差异；`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug，Go 与 sherpa 一致；详见 [QA.md](stt/sensevoice/QA.md)）；ASR 当前建议 no-go 切生产；切 ASR 前必须做生产语料 CER/WER/关键词回归**；N150 最新预览（第十二阶段）ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（RTF 0.428）、42s **19.298s**（RTF 0.459），文本全匹配，**ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa**；Go 稳态慢 FunASR 3.7–4.4×（五语种回归上一版 511a）；Python 2s 首次 2.834s 含懒加载、13.6s 1.429s、42s 4.729s RTF≈0.11；sherpa C++ N150 2s 0.144–0.154s、13.6s 0.889–0.970s，仍明显快于 Go（此前约 6–6.6×，倍率随轮次波动）；`sr` shape `[1]` 时本仓库 `Equal`/`If` 行为与 ORT 有差异，本包用标量 `sr` 规避（潜在运行时 bug 待查）；长音频仍依赖 int8 + VAD + 内存限制（`GOMEMLIMIT` 为软限制，建议 MemoryHigh/MemoryMax 兜底）；**fp32 长音频分段、最新默认二进制 `f024f404…` N150、最新二进制 `4eee82f6…` 并发/混合/语料/复测、生产切换/回滚尚未验证（上一版 `f6fe39b4…` 完成第十一阶段预览、`02f2df2c…` 完成第十阶段预览、`1ef1d24b…` 完成第九阶段完整 Wyoming，`511a91c9…` 已做五语种回归/混合/回滚准备，更早 `1b49cb35…` 已做并发/默认/混合，见上）**；**ASR 当前建议 no-go 切生产**。
- 包内仍不含重采样/混音、流式/取消与 HTTP 服务（HTTP 服务见 `cmd/voice-api`）；直接调用 `Recognizer.Transcribe` 仍是整段推理，不会自动分段。

> [!WARNING]
> **性能与部署风险：** 上述 TTS/STT 运行时**尚不能替代线上 TTS/STT 服务**。**B 方案（第十二阶段，已落地）**：图优化 ConstantOfShape/Exp 折叠 + 同类型 Cast/单输入 Concat 清理 + Pad 并行；本机 v00 完整 **417.6ms**（采样 400/410/431）、`tts-e2e` 424.5ms、harness 366–413ms；短句 `。` **137.0ms**、`a。` **163.7ms**；默认构建 v00 3.638–3.735s；maxAbs v00 **3.69921e-6** / 短句 7.74162e-8 / `a。` 7.31088e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 3.69921e-6。**第十三阶段 B 扩展实测（未保留；无新代码/新二进制；HEAD `a57ed14`）**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变；**worker 池**（临时实现）未达保留阈值（v00 ABBA 中位 **384.9→392.2ms**，慢约 1.9%；短句中位 142.2→136.1ms 含 201.9ms 离群；完整日志 403.16→419.31ms 未更快）、**K=11/7 完全展开**（未改代码；微基准 K=11 0.5–1.5%、K=7 2.5%，整体 v00 预计 <1%，icache 压力）均未采用、**已全部回滚**；**B 方案已到上限**：约束下继续安全小优化预期 **<1–2%**；已排除 worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。当前 profile（B 扩展实测）：wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78% flat/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；旧 profile（TTS 第八阶段）保留为历史。**N150 最新仍是 `4eee82f6…`（无新预览）**：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，TTS 仍是切生产的主要门槛；不要写已实时**；上一版 1.432s，约 −8%）、流式 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），文本全匹配；峰值 RSS 1.971/2.405/3.083/3.366GB，无 OOM；停止后生产 HTTP 200 / 服务 active。**同模型现网对比**：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68），Go 最新 0.424/1.317s 仍慢于 Python；sherpa-onnx C++ 仍明显快于 Go；**当前 Python/sherpa 更快；纯 Go 功能已完整但 TTS 未实时、ASR 慢于 FunASR 且慢于 sherpa。** **`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug**；**N150 五语种回归（更早 `511a91c9…`）：3/7 相同、4/7 不同；仅 7 条样本，不是 CER/WER 评测。** **N150 TTS 变体 A/B/C/D/E：当前默认仍最好/并列最好；不改默认/不为 N150 特化。** **go/no-go：不整体切双 go；TTS no-go；ASR 当前建议 no-go 切生产（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚）；生产仍 Python；未切生产、未做生产切换/回滚演练。** 未验证：最新默认二进制 `f024f404…` N150 实测、最新二进制 `4eee82f6…` 并发/混合/语料/变体复测、完整单二进制非 WAV 上传、fp32 长音频分段。**PGO 试验未采用**；`GOAMD64=v3` 本机无稳定收益、不改默认。**Pad 并行已落地（第十二阶段）**。长音频默认经 `stt/vad` + `LongTranscriber` 分段（≤10 s），不要关闭 VAD 或直接用 `Recognizer.Transcribe` 整段跑 42 s（约 9.7–9.8 GB，N150 8 GB 必 OOM）。

## 语音服务接入：`cmd/voice-api` 与 `cmd/wyoming-bridge`

本 fork 新增两种纯 Go 语音服务接入方式（模型权重外置）；**N150 非生产预览已完成（见下），未切生产、不替代线上**。

### `cmd/voice-api`：OpenAI 兼容语音 API

完整 flags、请求语义、错误码与 N150 风险见 [cmd/voice-api/README.md](cmd/voice-api/README.md)。

- 单进程 HTTP 服务：`POST /v1/audio/speech`（`audio/wav`）、`POST /v1/audio/speech/stream`（raw PCM s16le + `X-Audio-*` 头）、`POST /v1/audio/transcriptions`（16 kHz mono 16-bit PCM WAV → `{"text":...}`）、`GET /health`。
- 默认懒加载（首次请求才加载模型）；TTS 走 `tts/melotts`、ASR 走 `stt/sensevoice`；长音频默认经 `stt/vad` + `LongTranscriber` 分段（`-vad` 默认 true、`-vad-model` 空=自动发现 `<sensevoice-dir>/vad` 或父目录、`-vad-max-seconds` 默认 10 且校验 2–15）；显式 VAD 路径不存在启动报错，自动发现不到则能量回退；纯 Go 接收后端，不依赖 Python。
- 本机启动示例（模型目录如前述）：

```bash
go run ./cmd/voice-api \
  -listen 127.0.0.1:7890 \
  -melotts-dir /root/n150/work/tts-model \
  -sensevoice-dir /root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -asr-model int8
```

- N150：MeloTTS 目录已有 `/opt/light-tts/models/vits-melo-tts-zh_en`；SenseVoice 已上传并校验到 `/opt/asr-go/models/sensevoice`（`cmd/wyoming-bridge` 默认使用该路径），`cmd/voice-api` 通过 `-sensevoice-dir` 指定。**`cmd/voice-api` 未在 N150 部署/验证；`cmd/wyoming-bridge` 已完成 N150 非生产预览（见下）。**
- 性能/内存限制、只启用单一后端、`GOMEMLIMIT`、bridge 4096 字节流式读取语义等见该目录 README。

### `cmd/wyoming-bridge`：单二进制 Wyoming + Web UI + 进程内后端

完整说明与限制见 [cmd/wyoming-bridge/README.md](cmd/wyoming-bridge/README.md)。

- 把现有 Web/Wyoming bridge 以新目录纳入 fork，`web/index.html` 通过 `//go:embed` 内嵌；默认 `-tts-backend=http -asr-backend=http`，**保持现网 HTTP 后端行为**（不加载模型）。
- `-tts-backend=go` / `-asr-backend=go` 可直接进程内调用 `tts/melotts` / `stt/sensevoice`；go ASR 默认启用长音频分段（`-asr-vad` 默认 true、`-vad-model`、`-vad-max-seconds` 默认 10），走 `LongTranscriber`；显式 VAD 路径不存在默认回退能量并记日志，HTTP 默认路径未变；`go build ./cmd/wyoming-bridge` 得到单二进制（Web UI + Wyoming + 进程内模型；模型权重外置）。
- 与旧 bridge 的关系：该目录是现有 bridge 的 fork 内整理/原型，**未改动现有 `/root/n150/wyoming-bridge` 与 N150 环境**；默认仍走 HTTP 后端，go 后端为可选。
- 本机示例（同时启用进程内 TTS 与 ASR；内存有限时建议只开一个）：

```bash
go build ./cmd/wyoming-bridge

GOMEMLIMIT=2GiB ./wyoming-bridge \
  -tts-backend=go -asr-backend=go -asr-model=int8 \
  -melotts-dir=/root/n150/work/tts-model \
  -sensevoice-dir=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -listen 127.0.0.1:18300 -ui-listen 127.0.0.1:17860 \
  -settings-file /tmp/wb-go-both.json
```

- N150 默认模型目录（`cmd/wyoming-bridge` 的 `-melotts-dir` / `-sensevoice-dir` 默认值）：`/opt/light-tts/models/vits-melo-tts-zh_en` 与 `/opt/asr-go/models/sensevoice`；新目录 `/opt/asr-go/models/sensevoice` 与 `/opt/light-tts/wyoming-bridge-purego` 已上传并校验，生产旧目录未覆盖；预览已停止，**未切生产**。`silero_vad.onnx`（2.2 MB，MIT）需放到模型目录 `vad/` 或父目录 `vad/`（自动发现，缺失时回退能量分段）。
- 较早阶段本机开发副本**双 go 后端联合烟测**（非 N150；后续 ASR/TTS 优化见上）：TTS `。` 整段 1.48s / 流式 1.47s、ASR 2s 2.07s，测试进程峰值约 2.3GB；二进制 + Web API 约 1.9GB。
- 已知限制：非 WAV 上传（如 mp3/m4a/44.1k/立体声）在 UI 中仍走 ffmpeg；go ASR 只接受 16 kHz mono 16-bit；超长音频依赖 VAD 分段（默认开启，单段 ≤10s）；TTS 与 ASR 同进程内存叠加，8GB 机器需谨慎。

#### N150 非生产预览实测（第十二阶段，最新二进制；已完成，未切生产）

最新一轮预览使用最新 `wyoming-bridge-simd`（SHA `4eee82f6…5defed`；同轮默认二进制 `f024f404…12152f`，本轮未单独 N150 实测）重跑同一完整 Wyoming 全链路脚本；预览端口 **11300/17860** + 独立预览 settings，`GOMEMLIMIT=3GiB GOMAXPROCS=4`。现网 10300/7860、三个服务、生产 settings 全程未动；预览已停止、11300/17860 已释放；**未切生产**。完整 Wyoming 逐事件结果见 [deploy/README.md](cmd/wyoming-bridge/deploy/README.md) §5.1。

| 项目 | N150 第十二阶段最新预览结果（最新 SIMD 二进制 `4eee82f6…`） |
|---|---|
| TTS `。` | **0.424s** |
| TTS v00 `你好世界。` | **1.317s** / 1.022s 音频（**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%） |
| TTS 流式输入 | **1.446s**（22 chunks/90112B，`synthesize-stopped` 正常） |
| ASR 2s（int8） | **0.903s**（RTF **0.452**）→ `开饭时间` |
| ASR 13.6s（VAD 分段，int8） | **5.823s**（RTF **0.428**），文本逐字一致 |
| ASR 42s（VAD 分段，int8） | **19.298s**（RTF **0.459**），3× 标准文案逐字一致 |
| 峰值 RSS | TTS v00 后 **1.971GB**、流式后 **2.405GB**、13.6s 后 **3.083GB**、42s 后 **3.366GB**；无 OOM |
| 停止后 | 11300/17860 关闭；生产 HTTP 200 / 服务 active；生产 unit/服务与 settings 未动 |

- **结论：ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa；TTS v00 约 1.317s / 1.022s 音频（RTF≈1.29），仍约 1.3x 实时，不要写已实时；TTS 仍是切生产的主要门槛；ASR 当前建议 no-go 切生产、TTS no-go 维持；用户选 B（安全小优化、不做 INT8/汇编）；生产仍为 HTTP 后端，未切生产。** 本轮 ASR 2s/13.6s/42s 为 **0.903/5.823/19.298s**，文本全匹配（42s 3× 逐字一致），**FAILURES 0**。
- **B 方案低风险优化（第十二阶段，已落地）**：**（a）同类型 Cast / 单输入 Concat 清理**：新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`），pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`；保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat；异类型、类型未知、图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64 同型、bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）。TTS 静态扫描约 **303 个同类型 Cast、1 个单输入 Concat**，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。**（b）Pad 并行**：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel(len(out), workers, ...)` 按输出区间并行；`padParallelMin=2048`；`activeActConfig.ParallelOpsWorkers()` 优先，否则 `GOMAXPROCS`；`UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；新增 `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）。直接测 TTS 154 个 Pad：v00 串行 **18.22ms** → 并行 **9.68ms**；TTS ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。**（c）非 same-shape `binaryOp.func4` 未改**：实测 v00 仅 124 次/累计 **2.59ms**（约 0.6%），短句 248 次/1.79ms；降阈值收益 <0.5%，停止。**（d）共享 bias 广播已在 `289a271`**（每行 low/high 合并，5x16 每 tile **10→5 次**），本轮无新内核改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 已更慢，停止。**（e）本轮最后本机**：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；harness 366–413ms）；短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**。**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）。**
**B 扩展实测（第十三阶段，仅文档；无新代码/新二进制；HEAD `a57ed14`；最新 N150 仍 `4eee82f6…`，无新 N150 预览）：** 两项 B 扩展均未达保留阈值、已全部回滚——（1）**可复用 worker 池**（临时实现）：当前 v00 profile wall 428.96ms、CPU 1.02s、平均约 **2.38 核**（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78% flat/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；池化 ABBA：v00 baseline 405.49/405.74/380.75/380.77/386.58/383.20 中位 **384.9ms**，池化 394.48/411.31/362.23/400.39/389.89/373.76 中位 **392.2ms**（**慢约 1.9%，未达 ≥3%**）；短句中位 142.2→136.1ms 但含 201.9ms 离群；完整日志 v00 403.16→419.31ms 未更快；不采用。（2）**K=11/7 完全展开**（未改代码）：当前 5x16 通用分支已 5-tap→3-tap→1-tap 展开（K=5→5、K=7→5+2、K=11→5+5+1；K=3 专用全展开）；微基准 K=11 3916–3974 vs 3871–3920ns（0.5–1.5%）、K=7 2623–2631 vs 2556–2572ns（2.5%）；整体 v00 预计 **<1%**，增加 icache 压力，不采用；4-tap 不如现有 5-tap，K=5 已是单次 5-tap。**B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**；剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；约束下继续安全小优化预期 **<1–2%**；**B 方案已到上限**；已排除 worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。**维持 TTS no-go、ASR 当前 no-go 切生产；生产仍 Python，未切。**

- **N150 B 方案对比（本机 vs N150，如实记录）**：N150 v00 **1.317s**（上一版 1.432s，约 **−8%**；RTF≈1.29，仍约 1.3x 实时，不要写已实时），短句 **0.424s**、流式 **1.446s**；**本机收益与 N150 不同步，不要写 N150 因 B 方案显著变快**（本机完整 417.6ms / `tts-e2e` 424.5ms）；当前 profile 见第十三阶段（B 扩展实测）；旧 profile（TTS 第八阶段）保留为历史；**剩余仅非 same-shape binary（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制，6x16 已更慢停止）**。图分析归档 [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、K11+7+3 91.2%、唯一 2x 路径为 INT8 W8A8、质量风险高）。
- **与现网 Python / sherpa C++ 对比（同一模型，已核实）**：Python `melo-tts-api/app.py` 的 `MODEL_DIR=/opt/light-tts/models/vits-melo-tts-zh_en`，加载同一 `model.onnx`（sha256 `bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d`，与 Go 本地 `tts-model` 相同）；Python 用 sherpa-onnx C++/ORT（`MELO_THREADS=4`），Go 用纯 Go ONNX 运行时 + Go FST/lexicon 前端；**不是不同模型**。Python TTS `。` 0.179s、v00 **0.696s（RTF≈0.68）**；Go 最新 0.424/1.317s 仍慢于 Python。ASR：N150 sherpa-onnx 2.0.4 C++/ORT（`/opt/tts/bin/python`，4 线程）用同一 `model.int8.onnx` + tokens：2s → **`开饭时间`** **0.144–0.154s**、13.6s → 标准 66 rune **0.889–0.970s**，与 Go 一致；本机 Go fp32 2s 也 `开饭时间`。**`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug**；Go 与 sherpa C++ 文本一致。Python FunASR：2s 首次 2.834s（含懒加载；`开放时间`）、13.6s 1.429s、42s **4.729s（RTF≈0.11）**；Go 最新 0.903/5.823/19.298s（2s `开饭时间`）；sherpa C++ 仍明显快于 Go（此前约 **6–6.6×**；倍率随轮次/热态波动；纯 Go 约束下 matmul 内核已接近上限，不再重构 matmul 内核）。**当前 Python/Sherpa 均比纯 Go 快；纯 Go 功能已完整但 TTS 未实时、ASR 慢于 FunASR 且慢于 sherpa。详见 [QA.md](stt/sensevoice/QA.md)。**

**N150 TTS 构建变体 A/B/C/D/E（tts-analysis；干净 `3d98c26` 副本；变体测试时当前默认 `1ef1d24b…`；已清理）：**

- 当前默认（`conv1dTapNarrowTailsEnabled=false`、`conv1dTap5RowsEnabled=true`、`conv1dParallelMinWork=500000`、`GOAMD64=v1`）**仍是最好的/并列最好**；相对干净 base：**A 窄尾 v00 +0.8%**、**B 4 行 +6.3%**、**C 并行阈值 200k +0.2%**、**D `GOAMD64=v3` +2.2%**、**E A+C +1.3%**；相对当前默认 A/C/E 的 v00 慢 0.5–1.6%、短句差 −0.6%~+0.8%（噪声级）；**B 明确慢 6.3%**；**D 无稳定收益**。**结论：不改默认/不为 N150 特化**；保持 `conv1dTapNarrowTailsEnabled=false`、`conv1dTap5RowsEnabled=true`、`conv1dParallelMinWork=500000`、`GOAMD64=v1`。
- 热态数据：当前默认 `。` 0.4880/0.4668s、v00 1.5269/1.4924s（同轮 lead 0.461/1.444）；干净 base `。` 0.4991/0.4684s、v00 1.5316/1.4977s；TTS-only 峰值 1.69–2.11GB、最低 avail 4669–5074MB、无 OOM；变体 SHA 与完整记录见 `/root/n150/work/n150-tts-variants-phase9.md`（未入库，描述性引用）。**最新 `4eee82f6…` 未重复变体 A/B 测试。**

- **上一版 `f6fe39b4…`（阶段十一）预览历史**：TTS `。` 0.435s / v00 1.432s / 流式 1.421s；ASR 0.931/6.131/20.273s；RSS 1.983/2.390/3.120/3.406GB；**阶段十 `02f2df2c…`**：TTS 0.455/1.411/1.477s；ASR 0.944/7.027/21.083s；RSS 1.998/2.380/3.118/3.404GB；**阶段九 `1ef1d24b…`**：TTS 0.461/1.444/1.505s；ASR 0.934/6.104/20.380s；RSS 1.996/2.389/3.121/3.404GB；**阶段八 `511a91c9…`**：TTS 0.472/1.540/1.622s；ASR 0.932/6.308/20.454s；RSS 1.987/2.401/3.118/3.402GB；**阶段七 `1b49cb35…`**：TTS 0.506/1.753/1.855s；ASR 0.979/6.141/20.563s；RSS 1.996/2.402/3.122/3.412GB。更早历史见 deploy §5.1。**最新 `4eee82f6…` 未重复语料/混合/并发/变体测试；最新默认 `f024f404…` 未 N150 实测。**

**N150 ASR 五语种回归 + 混合后端 + 回滚准备（更早 `511a91c9…`；非最新 `4eee82f6…`；已清理；最新未重复）：**

- 7 个 WAV（`zh/en/ja/ko/yue` + `zh_2s`/`zh_13_6s`，上传到 `/tmp/asr-regression/`，未覆盖模型目录），FunASR HTTP 8001 vs 纯 Go 混合预览 `http TTS + go ASR`：**3/7 相同、4/7 不同**。`zh.wav` 两者均 `开饭时间早上九点至下午五点`（同）；`en.wav` FunASR `gold` vs Go int8 `code`（int8 退化，明确差异）；`ja.wav` 有差异（此前 fp32/Go 同样差异）；`ko.wav` FunASR 词内空格异常 vs Go 正常；`yue.wav` 同；`zh_2s.wav` FunASR `开放时间` vs Go `开饭时间`（已确认 FunASR PyTorch vs sherpa-onnx ONNX 管线差异）；`zh_13_6s.wav` 同（66 字）。
- 耗时：FunASR 0.262–1.517s、Go 1.026–5.662s（Go 稳态慢 **3.7–4.4×**；FunASR 服务已运行、非真正冷启动；Go 首次 1.058s/warm 1.026s）。**不是 CER/WER 评测，样本仅 7 条，不能推断整体质量。**
- 混合：`http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）、VmHWM **2,975.1MB** / 最低 avail **3,890.5MB**（含 13.6s Go ASR）；`go TTS + http ASR` TTS 短 0.558s / v00 1.624s、ASR 0.492s（`开放时间`）、HWM **1,152.9MB** / avail **5,712.2MB**；两方向可用、无 OOM/重启。
- 回滚备份：N150 `/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `/root/n150/work/n150-asr-regression.md` §4.2（工作区记录，未入库；未执行任何 systemctl 改动）。**最新 `4eee82f6…` 未重复语料/混合/并发测试；最新默认 `f024f404…` 未 N150 实测；生产仍 HTTP、未切。**

- **go/no-go 建议（tts-analysis，第十二阶段维持）：不整体切双 go；TTS no-go（保留现网 Python，等 RTF≈1.0 以内再评估）；ASR 当前建议 no-go 切生产**（五语种回归 `en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 FunASR 3.7–4.4×）。仅若业务强需求去 Python/PyTorch 依赖，以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，并先扩大语料回归/定文本基线。回滚触发条件：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续 <1GB、settings 被修改。**当前未切生产、未做生产切换/回滚演练。**
- **未验证**：最新默认二进制 `f024f404…` N150 实测、最新二进制 `4eee82f6…` 并发/混合/语料/变体复测、生产切换/回滚演练、完整单二进制非 WAV 上传、fp32 长音频分段。
- **下一步**：B 方案低风险优化已完成且 **B 方案已到上限**（ConstantOfShape/Exp 折叠、同类型 Cast/单输入 Concat、Pad 并行；B 扩展 worker 池、K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；当前 HEAD `a57ed14`；当前 v00 本机 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下继续安全小优化预期 <1–2%）；剩余仅非 same-shape binary（2.6ms/0.6% 未改）、共享 bias 广播已做（剩余 A 广播受寄存器限制）；**不做 INT8/量化、不写汇编（用户选 B）**，再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT；最新 N150 仍 `4eee82f6…`（v00 1.317s、RTF≈1.29，仍约 1.3x 实时；ASR 0.903/5.823/19.298s）；ASR 当前 no-go 切生产；ASR 性能不再重构 matmul 内核；N150 变体 A/B 当前默认最优，不改默认/不为 N150 特化；按 go/no-go 建议推进（当前未切）。`GOAMD64=v3` 本机无稳定收益、不改默认。
- 预览前只读核查、目标布局、构建与上传/切换/回滚步骤见 [deploy/README.md](cmd/wyoming-bridge/deploy/README.md)。

**更早二进制（`1b49cb35…` / `23c6f05e…`）的并发/默认/混合测试（非最新；已清理；最新 `4eee82f6…` 未重复）：**

- SIMD 并发 2 TTS+2 ASR：TTS 短 1.007s、v00 stream 3.868s、ASR 2s 2.253/4.285s，墙钟 4.286s，VmHWM 2,397.9MB，最低 available 4,458.0MB；42s ASR+短 TTS：17.360s / 0.802s，墙钟 17.363s，HWM 3,031.6MB，最低 available 3,821.2MB；均无 OOM/重启/协议 bug。
- 默认（无 SIMD，`23c6f05e…`）：TTS 短 1.999s、v00 8.031s；ASR 2s 1.546s、42s 32.836s；HWM 3,395.1MB，最低 available 3,522.1MB。
- 混合：go TTS+http ASR（TTS 短 0.592s、ASR 2s 0.853s；FunASR 文本 **`开放时间`**）；http TTS+go ASR（TTS 0.284s、ASR 2s 1.918s；**`开饭时间`**）；均可用。
- **`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（[QA.md](stt/sensevoice/QA.md)）；切 ASR 前仍需生产语料回归。**

> **两种接入方式的关系**：`cmd/voice-api` 是独立的 OpenAI 兼容语音 HTTP 服务（可单独使用，也可作为 bridge 的 HTTP 后端）；`cmd/wyoming-bridge` 把 Web UI + Wyoming + 可选进程内纯 Go 后端合到单二进制。**N150 第十二阶段最新预览已完成：ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa；五语种回归（更早 511a）3/7 相同、4/7 不同，ASR 当前建议 no-go 切生产；TTS v00 仍约 1.3x 实时（RTF≈1.29，不要写已实时；B 方案本机 v00 完整 417.6ms / `tts-e2e` 424.5ms，N150 v00 1.317s 较上一版约 −8%，但不要写 N150 因 B 方案显著变快），TTS no-go 维持；TTS 仍是切生产主要门槛**；与现网 Python/sherpa 对比均更快；`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug；**当前建议不整体切双 go，TTS no-go、ASR 当前 no-go 切生产（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚），未切生产**；完整单二进制仍需解决 ffmpeg/非 WAV 上传、TTS 性能与生产切换/回滚验收；当前生产默认仍为 HTTP 后端，尚未替代线上 TTS/STT 服务。

## 目标模型 / 硬件特化与调参记录

本 fork 的运行时优化默认保持通用 ONNX 算子语义；少量目标模型/硬件特化与调参（tap 融合 conv1d、1×1 conv 接入 tap、TTS 第七阶段 5x16/5 行自适应分组/K=1 专用无内层循环内核/K 循环 3-tap 展开、TTS 第八阶段 bias 融合/3 行尾/K 循环展开、TTS 第九阶段（部分落地）K=5 展开/bias 广播 low-high 合并、**图优化 ConstantOfShape/Exp 常量折叠 + 同类型 Cast/单输入 Concat 清理（第十一/十二阶段）**、**Pad 并行（第十二阶段 B 方案；B 扩展 worker 池/K=11/7 全展开未采用、已回滚，B 已到上限）**、4×16 GEMM 微内核、B packing 阈值、depthwise / ConvTranspose1d、MatMulInteger uint8 SIMD / `ctc_lo` 列块流水 / 1 行尾部 SIMD / 小 M 列切块、Where、elementwise SIMD，以及 `tts/melotts`、`stt/sensevoice`、`stt/vad`、服务适配层）逐项登记在 **[docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)**（含位置、触发条件、是否默认启用、回退、语义/精度影响、验证证据、Cast float→int8 saturate 项目约定、未合入/未采用实验与维护规则）。

- 通用运行时**不按模型名/层名硬编码**；上述调参按通用属性/形状/构建条件触发，正确性不依赖模型名。
- 调参数值基于本机（AMD Zen5 / 4 vCPU）与部分 N150 预览选定，换模型/硬件需复测；新增或修改任何特化须同步更新该清单与 [CHANGELOG](docs/CHANGELOG.zh-CN.md)。
- 模型适配包（MeloTTS / SenseVoice / VAD / 服务命令）独立于通用运行时；`/sdp` 零乘剪枝、PGO 构建、`GOAMD64=v3`、binary/小 OC ConvTranspose 并行（未合入；Pad 并行已在第十二阶段落地）、TTS 变体 A/B/C/D/E（当前默认最优，不改默认/不为 N150 特化）、低 OC 列拆分、已移除的 im2col packed-B/strided tap/6x16 等**未合入/未采用/已移除**实验只记录在该清单中，不视为已落地；ASR QA 参照见 [stt/sensevoice/QA.md](stt/sensevoice/QA.md)。

## 架构

从 `.onnx` 字节流到推理结果的 7 阶段流水线：

```
.onnx bytes
  → Reader / Decoder           protobuf 反序列化
  → Frontend IR               与 protobuf 解耦的模型表示
  → Canonical IR               归一化后的语义图 (Graph, Node, Initializer)
  → Analysis / Validation      图一致性 + opset 兼容性检查
  → Optimization Passes        常量折叠、BN/Norm/GELU 融合、Conv 融合、死节点消除
  → Execution Plan / Lowering  基于 slot 的编译计划 + Arena 预分配
  → Runtime / Kernels          使用纯 Go 内核执行推理
```

## 算子覆盖

按 [Operators.md](Operators.md) 表格逐行统计：本表共收录 **198** 个算子，其中纯 Go 已支持 **165** 个（约 83.3%；含部分支持的 `MatMulInteger`），未支持 **13** 个，暂不计划支持 **20** 个（合计未支持 33 个）。统计截至 2026/12/24，包含本 fork 新增的 6 个随机算子与 `MatMulInteger`。

- **算术 / 线性代数** — Add, Sub, Mul, Div, MatMul, Gemm, ...
- **激活函数** — Relu, Sigmoid, Softmax, GELU, ...
- **卷积 / 池化** — Conv, ConvTranspose（含本 fork 新增的 1-D）, MaxPool, AveragePool, ...
- **归一化** — BatchNormalization, LayerNormalization, InstanceNormalization, ...
- **形状 / 索引** — Reshape, Transpose, Gather, Scatter, Slice, ...
- **随机数生成** — RandomNormal, RandomNormalLike, RandomUniform, RandomUniformLike, Bernoulli, Multinomial（本 fork 新增）
- **RNN** — LSTM, GRU, RNN
- **控制流** — If, Loop, Scan
- **目标检测** — NonMaxSuppression, RoiAlign, DeformConv
- **Transformer** — Attention, RotaryEmbedding
- **量化** — DequantizeLinear, QuantizeLinear, QLinearConv, ..., MatMulInteger（部分支持）
- **信号处理** — DFT, STFT, MelWeightMatrix

完整列表：[Operators.md](Operators.md)

## 图优化

所有 pass 默认启用。可通过会话选项进行控制，用于调试或基准测试。

| pass 名称 | 说明 |
|---|---|
| `materialize_constants` | 将 Constant 算子转换为初始化器 |
| `fold_constants` | 预先计算仅由常量组成的子图（第十一阶段扩展 `ConstantOfShape`、`Exp`；TTS 图约 216 ConstantOfShape + 1 Exp 常量形状掩码） |
| `eliminate_noop_cast` | 第十二阶段 B 方案：删除源/目标类型相同的非图输出 Cast、单输入 Concat（保守静态类型推断；异类型/未知类型/图输出保留） |
| `fuse_pad_conv` | 将零值 Pad 吸收进 Conv 的 pads 属性 |
| `eliminate_dropout` | 移除 Dropout 节点 |
| `eliminate_identity` | 移除 Identity 节点 |
| `fuse_layer_norm` | 将分解形式的 LayerNorm 融合为 LayerNormalization |
| `fuse_rms_norm` | 将分解形式的 RMSNorm 融合为 RMSNormalization |
| `fuse_hardswish` | 将 Mul(x, HardSigmoid(x)) 融合为 HardSwish |
| `fuse_conv_add_bias` | 将 Conv + Add(常量) 折入 bias |
| `fuse_conv_batchnorm` | 将 Conv + BatchNorm 融合为 Conv |
| `fuse_conv_activation` | 将 Conv + ReLU/Clip/LeakyReLU 融合为 FusedConv |
| `fuse_conv_silu` | 将 Conv + Sigmoid + Mul 融合为 Conv(SiLU) |
| `fuse_matmul_add_bias` | 将 MatMul + Add 融合为 FusedMatMul |
| `fuse_mul_add_affine` | 将 Mul + Add 融合为 FusedAffine |
| `fuse_gelu` | 将 Div→Erf→Add→Mul→Mul 融合为 FastGELU |
| `fuse_conv_affine` | 将 FusedConv + FusedAffine 折入 post scale/bias |
| `simplify_transposes` | 移除恒等 Transpose 并合并相邻的 Transpose |
| `eliminate_dead_nodes` | 移除未使用的节点 |

**第十一阶段（TTS 图优化，已落地）**：`internal/optimize/general.go` 将 `ConstantOfShape`、`Exp` 加入 `foldableOps`，`fold_constants` 可折叠常量形状掩码（TTS 图约 216 个 `ConstantOfShape` + 1 个 `Exp`）；新增 `TestFoldConstantsConstantOfShapeAndExp`（`internal/optimize/passes_test.go`）；**通用 ONNX 优化、不按模型名**。

**第十二阶段（B 方案，已落地）**：新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`，pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`），保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat；异类型、类型未知、图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64/bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）；TTS 静态扫描约 303 个同类型 Cast、1 个单输入 Concat，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。本机 B 方案最新（折叠 + noop + Pad 并行）：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；harness 366–413ms）、短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 7.74162e-8 / `a。` 7.31088e-8，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**（maxAbs old-vs-new=0）、与 ORT maxAbs 仍 **3.69921e-6**。**N150 v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写已实时）**，短句 0.424s、流式 1.446s；**本机收益与 N150 不同步，不要写 N150 因 B 方案显著变快**。当前 profile 见第十三阶段（B 扩展实测）；旧 profile（TTS 第八阶段）保留为历史。**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；剩余仅非 same-shape binary（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制）；**Pad 并行已落地**（`internal/ops/slice_pad_tile.go`；154 个 Pad v00 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平），不再写未合入。图分析归档见 [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](docs/TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、K11+7+3 91.2%、唯一 2x 路径为 INT8 W8A8、质量风险高；未改报告内容）。

**第十三阶段（B 扩展实测，未保留；无新代码/新二进制；HEAD `a57ed14`）**：用户选 B 后两项 B 扩展均未达保留阈值、已全部回滚——**可复用 worker 池**（临时实现）：当前 TTS v00 profile wall **428.96ms**、CPU **1.02s**、平均约 **2.38 核**（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` **60.78% flat / 72.55% cum**、Load **7.84%**、memmove/Store **3.92%**、microKernel4x16 **2.94%**、Pad 闭包 **2.94%**、futex **1.96%**、schedule/goexit0 **2.94%**，scheduler/goroutine 约 **3–5%**；池化 ABBA v00 baseline 405.49/405.74/380.75/380.77/386.58/383.20 中位 **384.9ms**，池化 394.48/411.31/362.23/400.39/389.89/373.76 中位 **392.2ms**（**慢约 1.9%，未达 ≥3%**）；短句中位 142.2→136.1ms 但含 201.9ms 离群；完整日志 v00 403.16→419.31ms 未更快；不采用。**K=11/7 完全展开**（未改代码）：当前 5x16 通用分支已 5-tap→3-tap→1-tap 展开（K=5→5、K=7→5+2、K=11→5+5+1；K=3 专用全展开）；微基准 K=11 3916–3974 vs 3871–3920ns（0.5–1.5%）、K=7 2623–2631 vs 2556–2572ns（2.5%）；整体 v00 预计 **<1%**，增加 icache 压力，不采用；4-tap 不如现有 5-tap，K=5 已是单次 5-tap。**B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**；剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；约束下继续安全小优化预期 **<1–2%**；**B 方案已到上限**；已排除 worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。**最新 N150 仍 `4eee82f6…`（无新预览/无新二进制）：TTS v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时）、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s；TTS no-go、ASR 当前 no-go 切生产；生产仍 Python，未切。**

## 内核优化

可通过 `KernelConfig` 开启或关闭各项内核优化：

```go
kc := onnx.DefaultKernelConfig()
kc.UseTiledGEMM = false  // 禁用 tiled GEMM 以便对比
kc.MaxThreads = 4        // 限制并行度

sess, _ := onnx.NewSessionWithOptions(modelBytes,
    onnx.WithKernelConfig(kc),
)
```

| 字段 | 默认值 | 说明 |
|---|---|---|
| `UseTiledGEMM` | true | Mc=128/Nc=192/Kc=128 的 tiled GEMM + microKernel4x8（SIMD 4x16）+ B 面板打包；也是 tap 融合 conv1d 的门控之一（关闭则走旧 col+GEMM） |
| `UseDepthwiseKernel` | true | depthwise 直接内核（2-D 3×3 特化 + 任意 K×K、通道并行；3-D conv1d depthwise 直接内核）；conv1d 路径关闭或内核不适用时回退 im2col+GEMM |
| `Use1x1FastPath` | true | 1×1 Conv 跳过 im2col |
| `UseConvTransposeGEMM` | true | ConvTranspose 1-D 的 GEMM + col2im（支持 stride / dilation / 正负 pad / `output_padding` / `output_shape` / group / bias）；关闭时回退标量散射实现 |
| `UsePoolFastPath` | true | MaxPool 2×2s1/s2 / 3×3s2 特化 |
| `UseFastErf` | true | 用于 FastGELU 的多项式近似 erf |
| `UseParallelConv` | true | 大尺寸 Conv 的 goroutine 并行化（按 strip 动态分配） |
| `UseParallelOps` | true | Conv 以外算子（MaxPool / MatMul / 激活 / Resize / ReduceMean）的 goroutine 并行化 |
| `UseReduceFastPath` | true | ReduceMean 末尾连续轴的 fast path（GAP / LayerNorm 形状） |
| `UseWinograd` | true | 3×3 stride1 稠密卷积的 Winograd F(2×2,3×3)（FLOP 为直接法的 1/2.25；舍入结果与直接法不同） |
| `UseSIMD` | true | **（P0 + tap 融合 conv1d + 1×1 conv 接入 tap + 5x16 / K=1 专用 / bias 融合 + 3 行尾 / K 3-tap 展开 + K=5 展开 + bias 广播合并 / 图优化 + B 方案（noop Cast/Concat + Pad 并行） / 4×16 微内核 / elementwise SIMD 已优化；P1 / 完整接线待做）** float32 GEMM 的 AVX2+FMA 微内核（`internal/ops/gemm_f32_simd_amd64.go`、`gemm_packed_simd_amd64.go` 等）；float32、stride=1、group=1 dense conv1d 的 tap 融合（`conv1dF32FusedTapGemm`；不再 im2col/不复制 B panel；权重原 `[OC][C][K]` 读取；门控 `SIMDEnabled() && TiledGEMMEnabled()`；其余走旧 col+GEMM 回退；无新增公开字段），含 `1×1` 的 `conv1dF32K1TapGemm`（`conv1dK1TapEnabled` 默认 true；行尾 4/2/1 行；4 列窄尾 `conv1dTapNarrowTailsEnabled` 默认 false；`conv1dParallelMinWork=500000`）；**TTS 第七阶段**：5x16 融合内核（含 5x8/5x4，10 YMM 累加器+2B+1A=13 寄存器）；`conv1dTapGroupSize` 自适应行分组默认 5 行（`conv1dTap5RowsEnabled` 默认 true），5 行组不足以填满 worker 时回退 4 行；K=1 专用无内层循环内核 `conv1dK1Tap5x16/4x16/2x16/1x16` 等（`conv1dK1FastKernelEnabled` 默认 true，无 for k/无 im2col/B panel/权重打包）；K=5/7/11 通用分支每次展开 3 tap、保持 (ic,k) 顺序；**TTS 第八阶段**：bias 融合进 24 个 tap/K1 内核（签名加 bias；累加器从 0、store 前寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear；maxAbs 逐位不变）；3 行尾内核 3x16/3x8/3x4；2x16/1x16 与 8 列尾内核 K 循环按 3 展开（3x16 含 K=3 特化）；**TTS 第九阶段（部分落地）**：`gemm` 增加 K=5 展开（含 2x16/1x16 等既有路径）、bias 广播 low/high 合并；默认启用，maxAbs 不变；本机复测 455/487/450ms（host 波动，无明确可复现提升）、N150 v00 1.411s（约 −2.3% 含轮次噪声）；**TTS 第十一/十二阶段（图优化 + B 方案）**：`fold_constants` 加 ConstantOfShape/Exp（约 216+1）；`eliminate_noop_cast`（同类型 Cast/单输入 Concat 清理，TTS 静态扫描约 303+1，实际删除数未单独统计）；Pad 并行（`padDenseWithMode` 按输出区间并行，`padParallelMin=2048`；154 Pads 18.22→9.68ms，ABBA 411.6→400.3ms，短句持平）；本机 B 方案 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；bit-identical，ORT maxAbs 3.69921e-6；默认构建 v00 3.638–3.735s/maxAbs 8.769e-6；N150 v00 1.317s（RTF≈1.29，仍约 1.3x 实时）、短句 0.424s/流式 1.446s；B 方案已到上限（B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；当前 v00 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）；`GOAMD64=v3`/窄尾/4 行/并行阈值 A/B 均无净收益，当前默认最优，不改默认/不为 N150 特化；ASR `MatMulInteger` 的 uint8 AVX2 SIMD（4 行×16 列；普通层 ≤1MB 整块打包；`ctc_lo` 按列块流水 ≤512KB；尾部 1/2/3 行 1 行 SIMD；默认/非 SIMD 回退纯 Go）；仅 `GOEXPERIMENT=simd` 构建 + amd64 + AVX2/FMA 时启用（受本开关控制），默认构建为纯 Go 标量（conv1d 默认/非 tap 回退 im2col+GEMM；MeloTTS B 方案 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s/maxAbs 8.769e-6；bit-identical，ORT maxAbs 3.69921e-6；当前 profile（B 扩展实测）：wall 428.96ms/CPU 1.02s/平均约 2.38 核、conv1dTap5x16F32 60.78%/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%；旧 profile（TTS 第八阶段）保留为历史）。当前覆盖 P0 GEMM、tap conv1d（含 1×1、5x16、K1 专用、bias 融合/3 行尾、K=5 展开/bias 广播合并）、上述 conv 热路径、4×16 微内核与 Add/Sub/Mul/Div / LeakyRelu/Relu/FusedConv epilogue SIMD、ASR uint8 SIMD/列块流水/1 行尾部；通用 tiled / `FusedMatMul` 等尚未完全接线；N150 最新预览 SIMD v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时；上一版 1.432s，约 −8%；不要写 N150 因 B 方案显著变快）/ 短句 0.424s、流式 1.446s，ASR 本轮 0.903/5.823/19.298s（RTF≈0.43–0.46；仍约实时但慢于 FunASR/sherpa）；五语种回归后 ASR 当前建议 no-go 切生产；最新默认二进制 `f024f404…` 与 P1/完整接线未在 N150 测试；**PGO 试验未采用**；`GOAMD64=v3` 无稳定收益、不改默认 |
| `MaxThreads` | 0 | 最大 goroutine 并行数（0 = `runtime.GOMAXPROCS`） |

大型 MaxPool / MatMul / 激活等算子的并行化由 `UseParallelOps` 控制，并行度由 `MaxThreads` 控制。

> [!NOTE]
> SIMD 当前状态为 **P0 + tap 融合 conv1d + 1×1 conv 接入 tap + 5x16 / K=1 专用 / bias 融合 + 3 行尾 / K 3-tap 展开 + K=5 展开/bias 广播合并 + B 方案（图优化、同类型 Cast/单输入 Concat 清理、Pad 并行）+ 4×16 微内核 / elementwise SIMD 已优化、P1 / 完整接线待做**：只有使用 `GOEXPERIMENT=simd` 构建、平台为 amd64 且 CPU 支持 AVX2/FMA 时才可能启用 SIMD 内核；默认构建始终为纯 Go 标量实现，但 float32 dense stride=1/group=1 conv1d 在 SIMD+tiled 下走 tap 融合（不再 im2col/不复制 B panel；权重原布局直接读取；K=3 展开、K=5/7/11 通用分支每次展开 3 tap 并保持 (ic,k) 顺序；`outL` 补齐 8 的倍数（窄尾 4 的倍数）写私有 scratch 再裁回；行尾 3/2/1 行 + 4/2/1 行；`conv1dTapGroupSize` 自适应行分组默认 5 行（`conv1dTap5RowsEnabled` 默认 true），5 行组不足填满 worker 时回退 4 行；无新增公开 KernelConfig 字段），**1×1 conv 接入 tap**（`conv1dF32K1TapGemm`；`conv1dK1TapEnabled` 默认 true；**K=1 专用无内层循环内核** `conv1dK1Tap5x16/4x16/2x16/1x16` 等，`conv1dK1FastKernelEnabled` 默认 true，无 for k/无 im2col/B panel/权重打包；4 列窄尾 `conv1dTapNarrowTailsEnabled` 默认 false；`conv1dParallelMinWork=500000`；6x16 已移除、2x32/4x32 未采用），其余走旧 col+GEMM 回退；**TTS 第八阶段 bias 融合进 24 个 tap/K1 内核**（签名加 bias；累加器从 0、store 前寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear；maxAbs 逐位不变）；3 行尾内核 3x16/3x8/3x4；2x16/1x16 与 8 列尾内核 K 循环按 3 展开；`ConvTranspose1d` 为 GEMM + col2im、depthwise conv1d 为直接内核。SIMD 侧还有 4×16 AVX2+FMA GEMM 微内核、B panel packing 阈值 `M>=128`、Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退，逐位一致）、ASR uint8 AVX2 MatMulInteger（4 行×16 列；普通层 ≤1MB 整块打包；`ctc_lo` 按列块流水 ≤512KB、不分配 12.8MB；尾部 1/2/3 行 1 行 SIMD；int8 signed 仍纯 Go）与纯 Go 小 M 列切块。**B 方案（第十二阶段）本机最新**：v00 完整 `417.6ms`（采样 400/410/431）、`tts-e2e` 424.5ms（仅 folding 438.6ms）、harness 366–413ms、短句 `。` 137.0ms（采样 128.6–137.2）、`a。` 163.7ms；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 3.69921e-6 / 短句 7.74162e-8 / `a。` 7.31088e-8，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；bit-identical、ORT maxAbs 仍 3.69921e-6。**Pad 并行已落地**（154 Pads v00 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平），**不再写未合入**；**B 方案已到上限（B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；当前 v00 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**。**当前 profile（B 扩展实测）**：wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78%/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；**旧 profile（TTS 第八阶段）保留为历史**：`conv1dTap5x16F32` 61.47%/72.48% cum、BroadcastFloat32x8 10.09%、Pad 3.67%、StoreSlice 3.67%、microKernel4x16 1.83%、binaryOp.func4 0.92–1.83%、3x16/4x16 各 0.92%、Load 1.83%、ConvTranspose+col2im ~1.8%；平均 2.05–2.61 核（N150 2.74）；`GOAMD64=v3` 本机无稳定收益、不改默认构建；N150 候选开关：`conv1dTap5RowsEnabled=true`、`conv1dK1FastKernelEnabled=true`、`conv1dTapNarrowTailsEnabled=false`、`conv1dParallelMinWork=500000`。通用 tiled / `FusedMatMul` 等尚未完全接线；**N150 最新预览 SIMD 运行正常（无 SIGILL）**：ASR 本轮 **0.903/5.823/19.298s（RTF≈0.43–0.46；仍约实时）但慢于 FunASR/sherpa、五语种回归（更早 511a）3/7 相同/4/7 不同，当前建议 ASR no-go 切生产、TTS v00 1.317s（RTF≈1.29，仍约 1.3x 实时，不要写已实时）**；短句 0.424s/流式 1.446s；**本机收益与 N150 不同步，不要写 N150 因 B 方案显著变快**；**共享 bias 广播已在 `289a271`（5x16 每 tile 10→5 次），无新内核改动；非 same-shape binary 实测 <1% 未改；剩余 A 广播受寄存器限制，6x16 更慢已停**；N150 变体 A/B 当前默认最优，不改默认/不为 N150 特化；Python TTS v00 0.696s（RTF≈0.68）更快、sherpa C++ ASR 仍明显快于 Go（此前约 6–6.6×；倍率随轮次波动）；`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（[QA.md](stt/sensevoice/QA.md)）；最新默认二进制 `f024f404…` 与 P1/完整接线未在 N150 测试；PGO 试验未采用；不应将其视为全部完成或据此推断可生产替代（未切生产；建议 TTS no-go、ASR 当前 no-go、不整体切双 go）。

> **PGO 试验（未采用）**：使用 Go 1.26.8 `-pgo`，以 TTS v00 + ASR 13.6s 的 CPU profile 合并；同一 SIMD harness 交替测量：TTS v00 普通 0.49–0.59s vs PGO 0.51–0.61s；ASR 13.6s 普通 1.68–1.85s vs PGO 1.78–1.88s。**无稳定收益**（当前热点是手写 `archsimd` 微内核，PGO 主要优化 Go 控制流/内联），因此**不加入默认构建**；profile 不提交，harness 可保留在 `work`。详见 [MODEL_SPECIALIZATIONS](docs/MODEL_SPECIALIZATIONS.zh-CN.md) 与 [CHANGELOG](docs/CHANGELOG.zh-CN.md)。

## 性能分析

使用内置 profiler 可以按算子类型和按节点统计执行时间及内存分配：

```go
prof := onnx.NewProfiler()
prof.Enable()

sess, _ := onnx.NewSessionWithOptions(modelBytes,
    onnx.WithObserver(prof),
)

outputs, _ := sess.Run(input)

// 按算子类型输出汇总
fmt.Println(prof.Summary())
```

输出示例：

```
Op Profiling Summary (total: 45.2ms)
Op                           Calls   Total(ms)    Avg(ms)   Alloc(KB)
─────────────────────────────────────────────────────────────────────────
Conv                            26      32.1      1.235      1024.0  (71.0%)
MatMul                           2       5.3      2.650       256.0  (11.7%)
Relu                            24       3.1      0.129         0.0  (6.9%)
...
```

### Profiler API

| 方法 | 说明 |
|---|---|
| `NewProfiler()` | 创建 profiler（初始状态为禁用） |
| `Enable()` / `Disable()` | 启用 / 禁用性能分析 |
| `Reset()` | 清空已收集的数据 |
| `Summary()` | 返回汇总字符串 |
| `Results()` | 获取按算子类型划分的结果（按总耗时降序） |
| `NodeResults()` | 获取按节点划分的结果（按总耗时降序） |
| `TotalNs()` | 返回性能分析总耗时（纳秒） |

## 开发

### 构建与测试

```bash
go build ./...
go vet ./...
go test -v -timeout 0 ./...
```

> 说明：测试会读取 `testdata/` 下生成的测试用例，CI 中也是先生成测试数据再执行测试；首次运行完整测试前，建议先完成下一节的“测试与数据生成（含 random 模型）”步骤。
>
> 最新验证（2026-12-24 第十二阶段）：默认全量 `MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...` 均 exit 0（STT 默认约 26.53s / SIMD 约 9.25s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；`stt/sensevoice/QA.md` 与 N150 五语种回归记录（`n150-asr-regression.md`，未入库；回归基于更早 `511a91c9…`）记录 QA/参照。`tts/melotts` 前端测试需设置 `MELOTTS_MODEL_DIR`，未设置时 Skip；TTS 模型 smoke test 默认 Skip，需 `MELOTTS_E2E=1`；完整 TTS/STT 模型推理测试耗时且占用较多内存，机器内存紧张时请使用轻量测试命令、不要并发运行大模型测试。

### 测试与数据生成（含 random 模型）

生成测试数据（原有命令保持不变；`testdata/generate_test_models.py` 现已新增 `random_session` 用例）：

```bash
pip install -r requirements.txt
python testdata/generate_test_models.py
```

> 说明：测试数据生成需要 Python，并安装 `requirements.txt` 中列出的 `numpy`、`onnx`、`onnxruntime`。CI 中固定使用 Python 3.12（较新的 Python 版本可能尚无 `onnxruntime` wheel，从而导致数据生成失败）。若系统没有 `python` 命令，可改用 `python3`。
>
> 生成的测试数据目录（`testdata/ops/`、`testdata/ml/`、`testdata/models/`、`testdata/random/`）已在 `.gitignore` 中忽略。其中 `testdata/random/session/model.onnx` 由 `gen_random_session()` 生成，供会话级随机种子测试使用：该模型包含 1 个带显式 `seed` 的 `RandomNormalLike` 节点和 2 个无 `seed` 的节点，**不参与 ONNX Runtime 逐元素对比**，仅用于 Go 测试验证随机性行为。

本 fork 新增的测试：

| 测试文件 | 覆盖内容 |
|---|---|
| `onnx/random_seed_test.go` | 种子派生（会话 seed / 运行序号 / 节点序号）、节点 seed 注入且不修改原 IR、固定/随机模式的运行序号 |
| `onnx/random_session_test.go` | 同一 Session 固定 seed 时多次 `Run` / `RunDebug` 可复现；不同会话 seed 生效；节点显式 `seed` 优先；默认每次 `Run` 变化；同一次运行中多个无 seed 节点输出不同 |
| `internal/ops/random_test.go` | `RandomNormal`、`RandomNormalLike`、`RandomUniform`、`RandomUniformLike`、`Bernoulli`、`Multinomial` 的形状、dtype、分布统计、seed 可复现性与错误路径 |
| `internal/ops/matmul_integer_test.go` | `MatMulInteger` 的 uint8/int8、标量零点、int32 输出、3-D A × 2-D B、int32 累加 / 4 行任务组并行快速路径与错误路径；`TestMatMulIntegerSmallMTiledAndSIMD` / `TestMatMulIntegerTiledSIMDConfigParallel` 覆盖纯 Go 小 M 列切块、uint8 AVX2 SIMD（实现见 `internal/ops/matmul_integer_simd_amd64.go`）、aZP/bZP 0/77/121/255、N 非 16 倍数回退与 `UseParallelOps` 开关；`TestMatMulIntegerSIMDBlockedAndTail` 覆盖 `ctc_lo` 类大 B 列块流水打包、n%16!=0 列尾纯 Go 补齐、1/2/3 行尾 1 行 SIMD |
| `internal/ops/conv_transpose_1d_test.go` | 1-D `ConvTranspose` 的输出长度、padding、stride、bias 与维度分派 |
| `internal/ops/cast_bool_test.go` | bool（uint8）到 int64 / int32 / float64 的 `Cast` |
| `internal/materialize/uint8_scalar_test.go` | `uint8` / `int8` 标量数据存于 `int32_data` 的初始化器 |
| `internal/ops/pad_negative_test.go` | Pad 负 pads（裁剪）、裁剪 + padding（1-D / 2-D） |
| `internal/ops/pad_constant_test.go` | Pad `constant_value`：f32/f64/int32/int64/uint8/int8 保持 dtype；int64 大值、float64 精度不丢；旧版本 `value` 属性回退；Pad-18 `axes` + `constant_value` 组合 |
| `internal/ops/conv1d_fastpath_test.go` | 3-D `conv1d` float32 旧路径（im2col+GEMM）在默认/关闭 SIMD/关闭 tiled/关闭并行配置下的一致性与非 float32 回退（也是 tap 关闭/不适用时的回退路径） |
| `internal/ops/conv1d_tap_fastpath_test.go` | tap 融合 conv1d（stride=1、group=1；outL 非 8 倍数补齐）与旧 col+GEMM/float64 参考对照；K=1/3/5、dilation、负 pad、batch、OC 尾块、并行阈值；1×1 tap（`conv1dF32K1TapGemm`）、行尾 4/2/1 行、`conv1dTapNarrowTailsEnabled` 窄尾、`conv1dK1TapEnabled`/回退配置；第七阶段 5x16/5 行分组（`conv1dTap5RowsEnabled`/`conv1dTapGroupSize`）、K=1 专用内核（`conv1dK1FastKernelEnabled`）、K=5/7/11 3-tap 展开；**第八阶段新增：bias 融合（含无 bias/padded）、3 行尾（3x16/3x8/3x4）、K1/2x16/1x16/8 列尾 K 循环展开**；**第九阶段：K=5 展开（含 2x16/1x16 等路径）与 bias 广播 low/high 合并（maxAbs 不变）**；`stride!=1`/`group!=1` 走旧路径；默认构建下回退标量 |
| `internal/ops/opset18_semantics_test.go` | Pad 18 `axes`、Reduce `noop_with_empty_axes` / axes 优先级、Reshape `allowzero`、Split 18 `num_outputs`、LayerNormalization 多输出 |
| `internal/analysis/reshape_allowzero_test.go` | Reshape `allowzero` 的形状推断 |
| `internal/ops/conv1d_depthwise_test.go` | depthwise conv1d 直接内核与关闭/回退路径一致性 |
| `internal/ops/conv_transpose_1d_fastpath_test.go` | ConvTranspose1d GEMM+col2im 快速路径的一致性与非 float32 回退 |
| `internal/ops/resize18_test.go` | Resize 18 `axes`、`keep_aspect_ratio_policy`、`antialias`、`exclude_outside`（含组合/v10 忽略）、**`tf_crop_and_resize` + `roi`**（v11+/v10 报错、linear/cubic/nearest、axes、keep_aspect、extrapolation_value、roi 缺失/长度/空错误）、**Resize-19 `half_pixel_symmetric`**（`TestResizeHalfPixelSymmetricOpset19`：stretch / keep_aspect / scales / nearest / linear / cubic / antialias / exclude_outside / tf_crop 组合；v18 及更早显式版本报错）、非 4D 可分离插值、版本边界与错误路径 |
| `internal/ops/resize_nearest_test.go` | Resize nearest_mode tie 规则（`round_prefer_floor` 默认 frac==0.5 取小、`round_prefer_ceil` 取大、floor/ceil、未知模式报错）；Resize-10 无 `nearest_mode`、nearest 等价 floor/asymmetric、忽略 v10 `nearest_mode` 属性；Upsample-9 共享路径 asymmetric+floor（scale=2 不变、小数 scale 更正确） |
| `internal/ops/scatter_validation_test.go` | ScatterElements/ScatterND reduction 版本/取值校验（v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错）；ScatterElements int32/int64 indices、负索引、越界/rank/axis/updates shape/dtype 校验；ScatterND reduction 校验 |
| `internal/ops/convtranspose_validate_test.go` | ConvTranspose `auto_pad`（NOTSET/SAME_UPPER/SAME_LOWER/VALID）与 `output_shape` 校验/实现：与 pads 冲突、VALID+output_shape、SAME 公式含 output_padding/output_shape、output_shape 反推 pads 并忽略显式 pads、不可达/长度/非正报错；analysis conflict |
| `internal/ops/groupnorm_validate_test.go` | GroupNormalization 校验/语义：X/scale/bias f32、三输入、num_groups>0 且整除 C、scale/bias 形状；v18–20 `[num_groups]`、v21+ `[C]`、未知版本兼容；`stash_type` 版本校验；`[num_groups]` 按组展开 `[C]` 后非均匀 scale/bias 对齐 ORT |
| `internal/ops/cast_wide_test.go` | Cast 宽整型：目标 uint16/int16/uint32/uint64、源 int16/uint16/uint32/uint64 接既有目标；int→int 截断回绕；float→宽整型 saturate 偏差、uint64 >=2^64 特判 MaxUint64；CastLike 自动支持；f16/bf16 显式错误 |
| `internal/ops/bitwise_broadcast_test.go` | BitwiseAnd/Or/Xor 多向广播：标量/1D/尾部补维/非对称；不兼容 shape 报错；8 个整型全测；BitwiseNot 逐元素；含 ORT 期望值 |
| `internal/optimize/passes_test.go` | 图优化单测；**第十一阶段新增 `TestFoldConstantsConstantOfShapeAndExp`**：ConstantOfShape 常量 shape 输入物化、纯常量 Exp 折叠（动态激活不误折叠）；既有常量折叠/融合/死节点等用例 |
| `internal/optimize/noop_cast_test.go` | 图清理 B 方案：`TestEliminateNoopCast` —— int64 同型/ bool 同型 Cast 删除，float→int64 异型保留，未知类型保留，图输出保留，单输入 Concat 删除；保守静态类型推断 |
| `internal/ops/pad_parallel_test.go` | Pad 并行：`TestPadParallelMatchesSerial` —— 并行 vs 串行逐位一致、`UseParallelOps=false` 回退；覆盖 constant/reflect/edge、负 pads、constant 非零预填充；定向 `-race` 通过 |
| `internal/ops/split_cast_p1_test.go` | Split `split` 输入校验 / 与 `num_outputs` 互斥、`num_outputs > axis size` 末尾 0 块；Cast `UINT8` 目标、`float64 → int8`、bool 源归一化（int→int 回绕/float→int8 saturate 见 `cast_saturate_test.go`） |
| `internal/ops/bitwise_types_test.go` | `TestBitwiseTypeMatrix`：And/Or/Xor/Not 的 8 个整型（i8/i16/i32/i64/u8/u16/u32/u64，含负数为补码）矩阵、浮点错误、操作数类型不匹配错误 |
| `internal/ops/cast_saturate_test.go` | `TestCastIntegerWrapsAndFloatSaturates`：int32/int64/uint8/int8→int8/uint8 截断回绕（v13/18/19，`saturate` 不影响 int→int）；float32→int8/uint8 保留项目 saturate 夹取（与 ORT float→int 回绕不同，已记录偏差） |
| `internal/ops/layernorm_f64_test.go` | LayerNorm f64 单/多输出、Mean/InvStdDev（stash_type=1 float32）、`stash_type!=1` 多输出报错与版本边界 |
| `internal/analysis/split_inference_test.go` | Split 输出形状推断（常量 split / num_outputs、`num_outputs > axis size` 的 0 块、动态输入回退） |
| `internal/ops/gemm_simd_avx2_16_test.go`；`activation_simd_amd64_test.go`；`activation_simd_dispatch_test.go`；`binary_simd_dispatch_test.go` | 4×16 SIMD 微内核、activation SIMD helper 与 dispatch、Add/Sub/Mul/Div SIMD 路径及 `UseSIMD=false`/非 SIMD 回退一致性 |
| `internal/ops/where_fast_test.go` | `Where` 标量/广播快速路径（里程表增量索引）与回退正确性 |
| `stt/vad/vad_test.go` | VAD 配置校验、模型自动发现、短音频旁路/Disabled、能量分段、静音 0 段、分段不变量、Silero 概率与 ORT golden 对照、真实语音/回退 |
| `stt/sensevoice/long_test.go` | `LongTranscriber` 短音频旁路、Disabled、分段聚合、纯静音、错误/空音频、Int16、文本拼接与真实长音频（`TestLongAudioReal`） |
| `cmd/voice-api/*_test.go`；`cmd/wyoming-bridge/*_test.go`；`cmd/wyoming-bridge/go_asr_long_test.go` | OpenAI 兼容语音 API、单二进制 bridge 与 go ASR 长音频的回归测试（默认不加载模型；模型 smoke 门控 Skip） |

示例运行命令（可按需选择）：

```bash
go test -v ./onnx -run 'TestRandomSessionSeed|TestRandomNodeSeedDerivation|TestNodeForExecutionInjectsSeed|TestBeginRunSeedMode'
go test -v ./internal/ops -run 'TestRandom|TestBernoulli|TestMultinomial|TestMatMulInteger|TestConvTranspose1D|TestCastFromBool'
go test -v ./internal/materialize -run TestMaterializeUint8ScalarFromInt32Data
```

> 说明：`onnx/random_session_test.go` 依赖生成的 `testdata/random/session/model.onnx`；若尚未生成，该测试会跳过（`t.Skipf`），因此运行前需先执行上面的数据生成命令。随机算子不与 ONNX Runtime 做数值对比；README 中提到的 MeloTTS 零噪声对照（图级约 1e-9；端到端数值见 TTS 表）均属于外部验证，不是仓库自动测试。

### TTS / STT 测试

TTS 前端测试（不加载 ONNX 模型；需要模型目录中的 `lexicon.txt`、`tokens.txt` 与四个规则 FST；未设置 `MELOTTS_MODEL_DIR` 时 Skip）：

```bash
MELOTTS_MODEL_DIR=/path/to/vits-melo-tts-zh_en \
  go test -v ./tts/melotts -run 'TestFSTNormalization|TestFrontendTokenization'
```

TTS 模型 smoke test（默认 Skip；需同时设置 `MELOTTS_E2E=1` 与 `MELOTTS_MODEL_DIR`，合成 `"。"`）：

```bash
MELOTTS_MODEL_DIR=/path/to/vits-melo-tts-zh_en MELOTTS_E2E=1 \
  go test -v ./tts/melotts -run TestSynthesizeShortTextSmoke
```

STT 测试（模型/音频缺失时相关测试自动 Skip；可用 `SENSEVOICE_MODEL_DIR`、`SENSEVOICE_AUDIO_DIR` 覆盖默认路径；第十二阶段默认全量测试中 STT 约 26.53s、`GOEXPERIMENT=simd` 约 9.25s；内存占用较大；QA/参照核对与运行方法见 [QA.md](stt/sensevoice/QA.md)）：

```bash
go test -v ./stt/sensevoice
go test -v ./stt/vad -count=1   # 含真实 Silero 对照时需模型/音频；否则相关测试 Skip
```

`cmd/voice-api` 与 `cmd/wyoming-bridge` 的默认回归测试不加载模型（真实模型 smoke 默认 Skip）；可在根目录运行：

```bash
go test ./cmd/voice-api ./cmd/wyoming-bridge -count=1 -v
```

模型烟测（`VOICE_API_SMOKE=1`、`BRIDGE_GO_SMOKE=1`）命令见各目录 README。完整 `go test ./...` 已包含上述包。

> 说明：`tts/melotts` 默认只运行前端/后处理单测（不加载 170MB 模型）；模型 smoke test 由 `MELOTTS_E2E=1` 门控，默认 Skip，端到端数值对照为外部验证。`stt/sensevoice` 的 `TestPerfMetrics` 默认跳过（需 `SENSEVOICE_PERF=1`），性能命令与结果见 [stt/sensevoice/README.md](stt/sensevoice/README.md) 与 [stt/sensevoice/PERF.md](stt/sensevoice/PERF.md)。

### 生成 HTML 基准测试报告

```bash
go test -v ./onnx -run TestGenerateReport
```

### 新增算子

1. 在 `internal/ops/` 下的合适文件中实现 `opXxx`
2. 在 `internal/ops/opset.go` 的 `RegisterAll` 中注册
3. 在 `internal/ops/all_ops_test.go` 的 `unitTestedOps` 中添加（`TestRegisterAllHasUnitCoverage` 会强制检查覆盖率）
4. 在同一文件中添加单元测试
5. 在 `testdata/generate_test_models.py` 中添加 Python ORT 对比测试

> 说明：随机算子不参与 ORT 逐元素数值对比，其测试方式为 Go 单测与会话随机性测试（见 `internal/ops/random_test.go`、`onnx/random_session_test.go`）；若新增算子暂未加入 ORT 对比，需在 `Operators.md` 的 `Test` 列如实留空。

# 作者
高橋かずひと（Kazuhito Takahashi）(https://x.com/KzhtTkhs)

# 许可证
ONNX Pure Go Interpreter 采用 [MIT 许可证](LICENSE)。<br>
