# 目标模型 / 硬件特化与调参记录

本文档登记本 fork 中**针对目标模型（MeloTTS、SenseVoice）与目标硬件（本机开发机 / N150）**所做的特化、调参、模型适配与实验记录。更新日期：2026-12-24。

## 原则

1. **通用运行时默认保持通用 ONNX 算子语义**：`onnx`、`internal/ops`、`internal/analysis` 等通用运行时的优化按通用属性/形状/数据类型触发，不按模型名或层名分支。
2. **允许必要的目标模型/硬件特化与调参**，但每一项都必须在本清单登记：**位置、触发条件、是否默认启用、回退路径、语义/精度影响、验证证据**。
3. **禁止在通用运行时按模型名/层名硬编码**（例如按 `MeloTTS`、`SenseVoice`、`sdp`、`encoder` 等名字选择内核）。若确有必要，必须先列入本清单并说明原因；当前通用运行时未发现此类运行时分支。
   - 源码注释中出现的 `MeloTTS` / `SenseVoice` 仅用于说明目标形状/动机（如 `internal/ops/matmul_integer.go`、`internal/ops/where_fast.go`、`internal/ops/conv.go`），不参与分支判断。
   - `node.Name` 在通用运行时仅用于报错、profile/可视化以及 `If`/`Loop`/`Scan` 的作用域名等通用机制，不作为优化触发条件。
4. **模型适配包与通用运行时分离**：`tts/melotts`、`stt/sensevoice`、`stt/vad` 以及 `cmd/voice-api`、`cmd/wyoming-bridge` 是显式的模型/部署适配层，不修改通用 ONNX 算子语义。
5. **新增或修改任何特化/调参必须同步更新本文件与 [CHANGELOG](CHANGELOG.zh-CN.md)**；未合入的实验不得描述为已落地；若后续合入，必须先登记（若涉及可选开关，默认关闭）并补验证。

> 说明：本列表只记录**已落地/已存在**的能力。旧的 im2col 直写 packed B / strided tap 实验已移除；当前已落地的是 tap 融合 conv1d（含 TTS 第六阶段 1×1 conv 接入 tap）与 ASR `ctc_lo` 列块流水/1 行尾部 SIMD（见下表）。[README](../README.md) 中未合入的实验（如 `/sdp` 剪枝、PGO、6x16/2x32/4x32、binaryOp/Cast 分配优化）不在此列为已落地。当前生产仍为 HTTP 后端，**未切生产**；与现网 Python 同模型对比 Python TTS/ASR 更快，建议 TTS no-go、ASR 有条件 go、不整体切双 go。

## 一、通用运行时的目标负载调参（触发条件通用）

这些调参位于通用运行时，但阈值/微内核形状是按目标负载（MeloTTS + SenseVoice）与目标硬件（本机 AMD Zen5 / N150）选出的。**触发条件均为通用属性/形状/构建条件，无模型名或层名分支**；换模型/硬件可能需复测。

| 项目 | 位置 | 触发条件 | 默认启用 | 回退 | 语义/精度影响 | 验证证据 |
|---|---|---|---|---|---|---|
| 4×16 AVX2+FMA GEMM 微内核 | `internal/ops/gemm_f32_simd_amd64.go`（`microKernel4x16SIMD` 及 tiled GEMM 分派） | `GOEXPERIMENT=simd` 构建、amd64、CPU 支持 AVX2+FMA、`UseSIMD=true`、`UseTiledGEMM=true`，tiled 块满 16 列 | 是（满足构建/CPU/配置条件时；`GOEXPERIMENT=simd` 全量测试已覆盖） | 16 列余数依次回退 `4x8/2x8/1x8`、`4x4` 与标量 MxN；`UseSIMD=false`、非 SIMD 构建、非 amd64、CPU 不支持、`UseTiledGEMM=false` 走标量/简单 GEMM | GEMM 语义不变；浮点分块/累加顺序与标量可能不同（舍入差异），不保证与标量逐位一致 | `internal/ops/gemm_simd_avx2_16_test.go`、`gemm_simd_dispatch_test.go`、`gemm_simd_avx2_16_bench_test.go`；MeloTTS v00 与 ORT maxAbs 默认 8.77e-6 / 当前 SIMD 3.6992e-6（[README](../README.md)、[tts/melotts/README.md](../tts/melotts/README.md)）；默认 + SIMD 全量测试 |
| B panel packing 阈值 | `internal/ops/gemm_f32_simd_amd64.go`（`usePack := N > nc && M >= 128`）；标量 tiled 对应 `internal/ops/gemm_f32.go`（`M >= 8`） | 通用 tiled GEMM（含非 tap 回退路径）的 `N > nc` 且 `M >= 阈值` 时打包 B 面板；**tap 融合 conv1d 不再走 B panel/打包** | 是（SIMD tiled 阈值 `M>=128`；标量 tiled `M>=8`） | 不满足阈值或关闭 tiled/GEMM 时走非打包路径 | 仅影响内存布局/性能；GEMM 数值语义不变（浮点舍入同 GEMM 路径） | `gemm_simd_avx2_16_test.go`、tiled/packed 单测；MeloTTS/N150 预览间接验证；阈值按本机/目标形状调，换硬件/形状需复测 |
| **tap 融合 conv1d（TTS 第五阶段）** | `internal/ops/conv.go`（`conv1dF32Fast` 分派；`conv1dFusedTapEnabled` 默认 true）；`internal/ops/gemm_f32_simd_amd64.go`（`conv1dF32FusedTapGemm`、`conv1dTap4x16F32`/`4x8`/`4x4`、`2x16`/`2x8`/`2x4`、`1x16`/`1x8`/`1x4`） | 3-D float32 dense Conv1d、`stride==1`、`group==1`（支持 dilation、正/负 pad、K=1/3/5、N>1、任意 M/N 尾块）；`kc.SIMDEnabled() && kc.TiledGEMMEnabled()`；无新增公开 KernelConfig 字段 | 是（SIMD + tiled + 满足条件时；内部 `conv1dFusedTapEnabled` 默认 true） | `conv1dFusedTapEnabled=false`、`UseSIMD=false`、`UseTiledGEMM=false`、非 SIMD 构建、CPU 不支持、非 float32、`stride!=1`、`group!=1` 等走旧 col + GEMM 回退；**旧 im2col 直写 packed B 实验已移除（收益不稳定）；strided tap 路径已移除（短句更慢）** | conv1d 语义不变；浮点累加顺序可能不同于旧路径（舍入差异，不保证逐位一致）；权重按原 `[OC][C][K]` 直接读取，无重排/持久缓存；每 C 输出块只 load/store 一次；K=3 展开；`outL` 补齐到 8 的倍数（窄尾时 4）写私有 scratch 后裁回；行尾统一 4/2/1 行；按 4 行组并行；输入 scratch 复用，TTS 最大额外几 MB | `internal/ops/conv1d_tap_fastpath_test.go`（tap vs 旧路径/float64 参考/回退配置、1×1 tap、行尾 4/2/1 行、窄尾）、`conv1d_fastpath_test.go`；TTS v00 与 ORT maxAbs 默认 8.77e-6 / 当前 SIMD 3.6992e-6；本机最新 SIMD v00 564–584ms（min 564/中位约 576）、`。` 186.5–196.4ms（min 186.5/中位 192.4）、`a。` 187.3–215.2ms；无模型名分支（注释中 MeloTTS dense Conv1d 仅作动机） |
| **1×1 conv 接入 tap 内核（TTS 第六阶段）** | `internal/ops/conv.go`（`conv1dK1TapEnabled` 默认 true；`conv1dTapNarrowTailsEnabled` 默认 false；`conv1dParallelMinWork=500000`）；`internal/ops/gemm_f32_simd_amd64.go`（`conv1dF32K1TapGemm`） | 3-D float32 dense Conv1d、`K==1`、`stride==1`、`padLeft==0`、`padRight==0`、`outL==L`、`group==1`；SIMD+tiled；`conv1dK1TapEnabled=true`；直接使用输入 `[C,L]`，`L%8!=0` 仅在 scratch 中补齐 | 是（满足条件时）；`conv1dK1TapEnabled` 默认 true；4 列 128-bit 窄尾 `conv1dTapNarrowTailsEnabled` **默认 false**（本机略慢约 4%，N150 可构建前置 true 做 A/B） | `conv1dK1TapEnabled=false`、关闭/不满足 SIMD+tiled、`K!=1`、有 pad、`outL!=L`、`group!=1`、非 float32 等走原 1×1 直通 GEMM 或旧 col+GEMM；无 im2col/B panel/权重打包 | conv1d 语义不变；浮点累加顺序可能不同（舍入差异）；无权重重排/持久缓存；行尾统一 4/2/1 行（2x16/2x8/2x4、1x16/1x8/1x4）；`outL`/L 非 8 倍数时写 worker 私有 scratch 后仅复制前 L 列；无新增公开 `KernelConfig` 字段 | `internal/ops/conv1d_tap_fastpath_test.go`（1×1 tap vs 旧路径、K1TapEnabled 开关、窄尾、行尾、并行阈值）；本机最新 v00 SIMD 564–584ms（v00 阶段六后噪声内持平）、`。` 186.5–196.4ms、`a。` 187.3–215.2ms，maxAbs v00 3.6992e-6 / `。` 7.74e-8 / `a。` 7.31e-8；6x16 本机慢约 9% 已移除、2x32/4x32 未采用 |
| 3-D `conv1d` 旧路径（im2col + GEMM 与 K=1 直接输入） | `internal/ops/conv.go`（`conv1dF32Fast`；K=1 分支） | 作为 tap 不适用/关闭时的既有路径：3-D 输入 `[N,C,L]`、float32；K=1 特化额外要求 `stride==1 && padLeft==0 && padRight==0 && outL==L`；支持 stride/dilation/正负 pad/group/bias | 是（仅上述回退/非 tap 场景；并行阈值 `work > conv1dParallelMinWork`（500_000）且 `UseParallelConv`） | 非 float32 或不适用条件走原标量四重循环；`UseParallelConv=false` 或低于阈值串行 | conv1d 语义不变；im2col+GEMM 浮点累加顺序可能不同（舍入差异） | `internal/ops/conv1d_fastpath_test.go`（默认/关 SIMD/关 tiled/关并行对照、非 float32 回退、FusedConv 3D）、`conv1d_depthwise_test.go`；无模型名分支 |
| depthwise `conv1d` 直接内核 | `internal/ops/conv.go`（`depthwiseConv1dF32`；触发 `group > 1 && icPerGroup == 1 && L > 0`） | float32 conv1d 且 `UseDepthwiseKernel=true`；并行阈值 `N*OC*outL*K > 250_000` 且 `UseParallelConv` | 是（`UseDepthwiseKernel` 默认 true） | `UseDepthwiseKernel=false` 或条件不满足时回退 im2col + GEMM | depthwise conv1d 语义不变；浮点顺序可能不同 | `internal/ops/conv1d_depthwise_test.go`（直接内核与关闭/回退一致性、FusedConv depthwise）；无模型名分支；注释中 MeloTTS group=192 仅作动机说明 |
| `ConvTranspose1d` GEMM + col2im | `internal/ops/conv.go`（`convTranspose1dF32GEMM`） | 3-D 输入/权重、float32、`UseConvTransposeGEMM=true`；支持 stride/dilation/正负 pad/`output_padding`/`output_shape`/group/bias | 是（`UseConvTransposeGEMM` 默认 true） | `UseConvTransposeGEMM=false`、非 float32 或条件不满足时回退原标量散射实现 | TransposeConv 1-D 语义不变；浮点累加顺序可能不同；ORT 对比现有用例为 2-D，1-D 由 Go 单测覆盖 | `internal/ops/conv_transpose_1d_fastpath_test.go`、`conv_transpose_1d_test.go`（输出长度/padding/stride/bias/回退）；TTS v00/短句 maxAbs；无模型名分支 |
| `MatMulInteger` 快速路径 | `internal/ops/matmul_integer.go`（`matmulIntegerDense` / `matmulIntegerRows4`） | 当前通用子集：A rank≥2、B 为 2-D、A/B 同为 uint8 或同为 int8、零点为标量 u8/i8；`k,n,m > 0`；uint8 可走下方 SIMD，int8 signed 始终纯 Go | 是（支持子集内默认走快速路径；并行条件 `m*k*n >= 1<<20` 且 `workers>1`；`workers` 来自 `KernelConfig.ParallelOpsWorkers()`，受 `UseParallelOps`/`MaxThreads` 控制） | 尾部/少于 4 行走单行内核 `matmulIntegerRow`；并行关闭或低于阈值走串行；**不支持**的 N-D B 广播/逐通道零点等报错（未实现，不是回退） | 整数精确：int32 累加/按模 2^32 语义与参考及旧实现一致；每个输出元素按 k 顺序累加 | `internal/ops/matmul_integer_test.go`（reference、kernel、`UseParallelOps`/`MaxThreads` 切换）；`stt/sensevoice` int8 测试；注释中 SenseVoice 形状（K=512/2048、N=512..25055、M≈T）仅作动机 |
| `MatMulInteger` uint8 AVX2 SIMD（ASR 第三/四阶段） | `internal/ops/matmul_integer_simd_amd64.go`（build tag `goexperiment.simd && amd64`；`matmulIntegerSIMUTry` / `matmulIntegerSIMD4Uint8` / `matmulIntegerSIMD1Uint8`）、`internal/ops/matmul_integer_simd_fallback.go`；调用入口 `internal/ops/matmul_integer.go` | `GOEXPERIMENT=simd` + amd64 + AVX2；A/B 均为 uint8、标量零点；`m>=4`、`n>=16`、`k>0`、`m*k*n >= 1<<20`；普通层 B ≤ **1MB** 走整块打包（需 `n%16==0`）；**B > 1MB 走列块流水打包（见下）**；其他输入返回 false | 是（满足条件时；仅 SIMD 构建）；默认构建由 fallback 返回 false | 不满足条件、默认构建、非 uint8、**int8 signed** 返回 false，走纯 Go 4 行/列切块内核；`m<4` / 短音频走纯 Go；小 B 且 `n%16!=0` 走纯 Go；大 B 的末尾 0–15 列纯 Go 补齐 | 整数精确：使用 `Σ(A-aZP)(B-bZP) = ΣA*B - bZP*ΣA - aZP*ΣB + K*aZP*bZP`；`A*B ≤ 255×255` 用 256-bit `Uint16x16.Mul`（不溢出）再宽化到 2×`Uint32x8` 累加，结果与参考/纯 Go 按模 2^32 逐位一致；B panel 打包 `[panel][k][16]`，`sync.Pool` 复用；**尾部 1/2/3 行用 1 行 SIMD 内核 `matmulIntegerSIMD1Uint8`**；不改 fp32 GEMM/conv | `internal/ops/matmul_integer_test.go`：`TestMatMulIntegerSmallMTiledAndSIMD`、`TestMatMulIntegerTiledSIMDConfigParallel`、`TestMatMulIntegerSIMDBlockedAndTail`（含 aZP/bZP 0/77/121/255、N 非 16 倍数回退、`UseParallelOps=false`）；`stt/sensevoice` 默认+SIMD 全量测试；本机 SIMD 2s **0.319/0.336s**（RTF 0.160/0.168）、13.6s 整段 **1.679s**（RTF≈0.123）、13.6s 分段 **1.825s/2.687GB**；VmHWM after_13s 3,225,300kB（≤阶段六）；[PERF.md](../stt/sensevoice/PERF.md) |
| **`ctc_lo` 大 B 按列块流水打包 + 1 行尾部 SIMD（ASR 第四阶段）** | `internal/ops/matmul_integer_simd_amd64.go`（`matmulIntegerSIMUint8Blocked`、`matmulIntegerSIMD1Uint8`、`simdFullPackLimitBytes=1MB`、`simdBlockPackLimitBytes=512KB`） | B > 1MB（如 `ctc_lo` 12.8MB）按列块（每块 ≤512KB）打包，缓冲来自 pool；每块打包一次，所有行组任务复用该块；完整 16 列面板走 SIMD，末尾 0–15 列（`ctc_lo` 15 列）按行纯 Go 补齐；全路径尾部 1/2/3 行用 1 行 SIMD | 是（SIMD 构建且满足上述条件时） | 默认/非 SIMD、int8 signed、`m<4`、MAC 不足、k 过大单块放不下 16 列面板等返回 false/走纯 Go；列尾纯 Go | 整数精确：打包/流水不改变按 k 顺序的 int32 模 2^32 结果；**不分配 12.8MB**（pool 复用 ≤512KB），降低临时分配/VmHWM；`binaryOp`/Cast 分配优化未改（上限约 3–5%，风险/收益不划算） | `internal/ops/matmul_integer_test.go`：`TestMatMulIntegerSIMDBlockedAndTail`（`ctc_lo` 类大 B、n%16==0/!=0 列尾、1/2/3 行尾、1MB 边界、aZP/bZP 0/128/200/255）；本机 SIMD 2s 0.319/0.336s、13.6s 1.679s、分段 1.825s/2.687GB；profile `matmulIntegerSIMD4Uint8` 53.9% flat/58.4% cum（已含 ctc_lo），tail/纯 Go 4 行已从 top 消失；[PERF.md](../stt/sensevoice/PERF.md) |
| `MatMulInteger` 小 M 列切块（纯 Go，默认构建也生效） | `internal/ops/matmul_integer.go`（`matmulIntegerDense` 并行分支，`blocks=4`） | 纯 Go 回退路径且 `workers>1`、`m>=4`、`groups < workers*4`、`n>=64` 时按列切块（4 块）；小 M（如 2s M=37）减少 worker 尾延迟；SIMD 路径也有同类列切块 | 是（默认构建与 SIMD 回退路径；低于阈值/workers=1 串行） | 不满足条件或大 M 保持整行任务；`UseParallelOps=false`/`MaxThreads=1` 串行 | 整数精确：每行内 k 顺序不变，结果与逐项参考一致 | `TestMatMulIntegerSmallMTiledAndSIMD`、`TestMatMulIntegerTiledSIMDConfigParallel`；2s M=37 尾延迟改善（PERF F 节） |
| `Where` 标量/广播快速路径 | `internal/ops/where_fast.go`（`whereBroadcastCond`）与 `internal/ops/unary.go` 分派 | `x` 或 `y` 为标量（`Len()==1`）且另一侧与输出同形，`cond` 可广播到输出；子情形：`cond` 与输出同形、`cond` 标量、一般广播（里程表增量索引） | 是（满足条件时自动走快速路径，无专用开关） | 不满足条件走通用广播循环（逐元素 `BroadcastIndex`） | 结果与通用广播路径逐元素一致（`cond` 只决定选择，不参与算术） | `internal/ops/where_fast_test.go`（标量/广播与回退）；注释中 SenseVoice 注意力 mask 形状仅作动机；无模型名分支 |
| Add/Sub/Mul/Div float32 SIMD | `internal/ops/binary_simd_amd64.go`（`dispatchBinaryOp` 调用） | `GOEXPERIMENT=simd`、amd64、AVX2+FMA、`UseSIMD=true`（`SIMDEnabled()`）、float32、同形或标量广播 | 是（满足条件时） | `UseSIMD=false`、非 SIMD 构建、非 amd64、CPU 不支持、非 float32、尾部元素走标量 | **逐位一致**（同一舍入：`divps/divss`；每个元素独立） | `internal/ops/binary_simd_dispatch_test.go`；`onnx/kernel_config_simd_test.go`；默认 + SIMD 全量测试 |
| LeakyRelu / Relu / FusedConv epilogue SIMD | `internal/ops/activation_simd_amd64.go`、`internal/ops/activation.go`、`internal/ops/conv.go`（`simdEpilogueWorkers`） | `GOEXPERIMENT=simd`、amd64、AVX2+FMA、`UseSIMD=true`（`activeActConfig`/`activeConvConfig` 的 `SIMDEnabled()`）、float32；覆盖 LeakyRelu、Relu 及 FusedConv 的 relu/leakyrelu/clip/affine epilogue | 是（满足条件时） | `UseSIMD=false`、非 SIMD 构建、非 amd64、CPU 不支持、非 float32、尾部元素走原标量路径；`activation_simd_fallback.go` 在非 SIMD 构建返回 false | **逐位一致**：`Merge` 保留 -0/NaN 与标量条件分支一致，尾部标量；clip 保持先 `v<lo` 后 `v>hi` 顺序 | `internal/ops/activation_simd_amd64_test.go`、`activation_simd_dispatch_test.go`、`conv1d_fastpath_test.go`（FusedConv）；默认 + SIMD 全量测试 |
| 其他并行/内核开关与默认值 | `onnx/kernel_config.go`（`KernelConfig` / `DefaultKernelConfig`）；`internal/ops/*` | 通过 `onnx.WithKernelConfig` 或默认配置控制 | 默认全部 true（见下表）；`MaxThreads=0` 表示 `runtime.GOMAXPROCS` | 置 false 或降低 `MaxThreads` 关闭/限制对应优化；具体回退见各行 | 通用性能开关，不改变 ONNX 语义；浮点 SIMD/GEMM 路径与标量可能有舍入差，elementwise 已声明逐位一致 | `onnx/kernel_config_test.go`、`onnx/kernel_config_simd_test.go`、各算子单测；默认 + SIMD 全量测试 |

### `KernelConfig` 默认值（可调）

| 字段 | 默认 | 说明 |
|---|---|---|
| `UseTiledGEMM` | true | microKernel tiled GEMM（vs simple ikj loop） |
| `UseDepthwiseKernel` | true | depthwise 直接内核（2-D 与 3-D conv1d） |
| `Use1x1FastPath` | true | 1×1 Conv 跳过 im2col |
| `UseConvTransposeGEMM` | true | ConvTranspose 1-D 的 GEMM + col2im（其余走原实现） |
| `UsePoolFastPath` | true | MaxPool 2x2s1/s2、3x3s2 特化（通用 2-D 池化） |
| `UseFastErf` | true | FastGELU 的 erf 多项式近似（通用近似，非模型特化） |
| `UseParallelConv` | true | 大卷积并行；conv1d 默认 `work > conv1dParallelMinWork`（包内变量，500_000），depthwise conv1d `N*OC*outL*K > 250_000` |
| `UseParallelOps` | true | 非卷积并行（pool/matmul/activation/resize/reduce 等） |
| `UseReduceFastPath` | true | ReduceMean 尾部轴快速路径（GAP/LN 形状） |
| `UseWinograd` | true | 3x3 stride-1 dense conv 的 Winograd F(2x2,3x3)（通用卷积） |
| `UseSIMD` | true | float32 GEMM/conv 热路径与 elementwise SIMD；仅 `GOEXPERIMENT=simd` + amd64 + AVX2/FMA 实际启用 |
| `MaxThreads` | 0 | 并行 goroutine 上限；0 = `runtime.GOMAXPROCS` |

并行辅助常量（按目标负载调参）：`MatMulInteger` 并行阈值 `m*k*n >= 1<<20` MAC；uint8 SIMD 另有 `m>=4`、`n>=16`、MAC `>=1<<20` 等触发条件，普通层 B ≤1MB 整块打包（需 `n%16==0`），大 B（`ctc_lo`）按列块 ≤512KB 流水；轻量 elementwise 并行阈值 `cheapParallelMin = 2*1024*1024`；packed GEMM 阈值见 `internal/ops/gemm_packed*.go`（`M*pb.N*pb.K < 500_000` 串行）；conv1d 并行阈值 `conv1dParallelMinWork = 500000`（包内变量，非公开 KernelConfig）；tap 4 列窄尾开关 `conv1dTapNarrowTailsEnabled` 默认 false。这些数值可在换模型/硬件时复测调整；调整后须更新本清单与 CHANGELOG。

> **调参来源**：上述微内核形状与阈值是在本机（AMD Zen5、4 vCPU）微基准/实测以及部分 N150 预览上选出的；N150 是 4×Gracemont（AVX2/FMA、无 AVX-512）。换模型、换 CPU 或编译器/Go 版本可能改变最优值，需重新测量；**正确性不依赖模型名**，通用路径始终可按配置回退。

### 已记录的项目约定/偏差：Cast 的 float→int8/uint8 saturate

- **位置**：`internal/ops/unary.go`（`opCast`）。**触发**：Cast 源为 float32/float64、目标为 INT8/UINT8（项目对 float→INT32 也有相同既有夹取；float→INT64 直接转换）。这是项目既有约定，不是模型特化。
- **默认/可调**：`saturate` 属性默认 1 → 先夹取到目标范围再转换；`saturate=0` → 直接转换（Go 转换）。无新增公开开关。
- **语义/偏差**：ONNX/ORT 对 float→int 采用回绕/截断；本项目保留既有 `saturate` 夹取行为（例如 float32 `-200.9`→INT8 `-128`、`300`→`127`；`255.9`→UINT8 `255`），与 ORT 的 float→int 回绕不同，**属于已记录的项目偏差**；**目标模型（MeloTTS/SenseVoice）不使用越界 float→int8/uint8 Cast，不受影响**。
- **整数→整数**：已按 ONNX/ORT 修正为截断回绕（v13/v18/v19 均如此；`saturate` 不影响 int→int）；lead 修正了上一版“饱和”实现。
- **验证**：`internal/ops/cast_saturate_test.go` 的 `TestCastIntegerWrapsAndFloatSaturates`（int32/int64/uint8/int8→int8/uint8、float32→int8/uint8、v13/18/19 边界）；Cast 修正后 `internal/ops` 默认+SIMD 已复测通过。

## 二、本质模型适配包（显式特化，独立于通用运行时）

以下包/命令是模型或部署适配层，**不会修改通用 ONNX 算子语义**。调用方显式选择使用它们；模型权重、词典、FST、VAD 模型等资产不随仓库分发。

| 适配层 | 位置 | 性质与触发 | 默认启用 / 可关闭 | 回退/边界 | 语义/精度影响 | 验证与参考 |
|---|---|---|---|---|---|---|
| MeloTTS TTS 适配 | `tts/melotts/` | 显式导入/调用 `melotts.New`、`NewFrontend`、`Synthesize`、`SynthesizeStream`；实现 MeloTTS 前端与模型输入/后处理约定 | 包内默认参数按现网服务；可用 `With*` / `WithSynth*` 覆盖（见下） | 无模型/无文本等返回错误；OOV 静默丢弃；非该模型不适用 | 复刻 sherpa-onnx/MeloTTS 前端与 `ScaleSilence` 行为（含已知怪癖）；不影响通用算子 | 前端与 kaldifst/sherpa 对照；smoke `TestSynthesizeShortTextSmoke`（`MELOTTS_E2E=1`）；[tts/melotts/README.md](../tts/melotts/README.md) |
| SenseVoice STT 适配 | `stt/sensevoice/` | 显式调用 `sensevoice.New` / `Transcribe` / `TranscribeInt16`；可选 `NewLongTranscriber` | `Model=auto`（优先 fp32，其次 int8）、`Language=auto`、`ITN=false`（woitn）；`Options.Threads=0` 默认 GOMAXPROCS | 缺模型/不支持模型/非法参数报错；`ITN=true` 或指定语言按调用方选项；长音频需 VAD/LongTranscriber | 前端特征/解码/后处理对齐 sherpa/FunASR；int8 可能精度退化（如 `gold`→`code`）；ITN 开启会改变文本 | `stt/sensevoice` 单测/模型测试/特征参考；[stt/sensevoice/README.md](../stt/sensevoice/README.md)、[PERF.md](../stt/sensevoice/PERF.md) |
| VAD/长音频分段 | `stt/vad/` | 显式调用 `vad.NewSegmenter`；`cmd/voice-api`/`cmd/wyoming-bridge` go ASR 默认接入 | 默认 `MaxSegmentSeconds=10` 等（见下）；`Disabled=true` / `-vad=false` / `-asr-vad=false` 关闭 | VAD 模型缺失/加载或推理失败默认回退能量分段；`StrictVAD=true` 时报错；短音频（≤10 s）不跑 VAD 原样单段 | 只决定分段边界，不改 ASR 语义；分段边界可能带来个别词/空格差异；时间戳为近似值 | `stt/vad/vad_test.go`（含 Silero 概率与 ORT golden 对照、真实语音/回退）；[stt/vad/README.md](../stt/vad/README.md) |
| OpenAI 兼容语音服务 | `cmd/voice-api/` | 显式运行 `cmd/voice-api`；HTTP 端点 `/v1/audio/speech`、`/v1/audio/speech/stream`、`/v1/audio/transcriptions`、`/health` | 默认懒加载、TTS/ASR 启用；ASR 长音频默认 VAD（`-vad=true`、`-vad-max-seconds=10`）；CLI `-asr-model` 默认 `auto` | 后端禁用/加载失败返回 503；显式 `-vad-model` 不存在启动报错；自动发现失败回退能量分段 | 适配 OpenAI 请求/响应/错误；不改变底层模型语义；不重采样/混音 | `cmd/voice-api` 回归测试与门控真实模型烟测；[cmd/voice-api/README.md](../cmd/voice-api/README.md) |
| Web/Wyoming 单二进制桥接 | `cmd/wyoming-bridge/` | 显式运行 `cmd/wyoming-bridge`；默认 `-tts-backend=http -asr-backend=http` 保持现网行为；`=go` 时进程内调用适配包 | 默认 HTTP 后端不加载模型；go ASR 默认 `-asr-vad=true`、`-vad-max-seconds=10`；**N150 go/preview service 文件显式 `-asr-model=int8`**（CLI `-asr-model` 默认 `sensevoice`，go 模式等价 auto） | 非法 backend/目录/模型启动失败；显式 VAD 路径缺失回退能量并记日志；HTTP 默认路径不变 | 适配 Wyoming/Web UI 协议；go ASR 仅 16k mono 16-bit；非 WAV/44.1k/立体声在 UI 仍走 ffmpeg；不改底层模型语义 | `cmd/wyoming-bridge` 回归/烟测；N150 预览（[deploy/README.md](../cmd/wyoming-bridge/deploy/README.md) §5.1）；[cmd/wyoming-bridge/README.md](../cmd/wyoming-bridge/README.md) |

### 2.1 `tts/melotts`（MeloTTS，显式模型适配）

- **固定模型约定**：NFC（`golang.org/x/text/unicode/norm`）→ 规则 FST 默认顺序 `date.fst`、`number.fst`、`phone.fst`、`new_heteronym.fst` → 小写/标点替换 → 切词 → PhraseMatcher（最多 10 个 word 的贪心最长匹配）→ lexicon（整词 → 标点 → 逐字符/逐字节回退）→ 切句 → AddBlank → 模型参数 → `ScaleSilence`。
- **默认模型参数**：`sid=1`（模型 `n_speakers=1`；`WithSpeakerID` 对单说话人无效）、`noise_scale=0.667`、`noise_scale_w=0.8`、`length_scale=1.0`、`speed=1.0`、`silence_scale=0.2`；`speed != 1` 时按 sherpa 语义覆盖 `length_scale=1/speed`；输出 44100 Hz 单声道；`AddBlank` 在首尾与 token 间插入 0，`L=2*n_phones+1`、`add_blank=1` 对应模型输入约定。
- **OOV/别名/已知怪癖**：OOV 静默丢弃（与 sherpa `Ignore OOV` 对齐）；内置别名 `呣→母`、`嗯→恩`。按现网行为复刻：`number.fst` 先把数字转中文，因此当前规则顺序下 `phone.fst` 对常见手机号几乎不触发；`new_heteronym.fst` 插入的 `#$|行长|$#` 标记不被 lexicon 识别，`副行长` 会被拆成 `副+行(xíng)+长`；当前没有自动修正开关（详见 [tts/melotts/README.md](../tts/melotts/README.md)）。
- **静音压缩**：默认 `silence_scale=0.2`，`ScaleSilence` 的静音区间长度按 `int(float32(length) * scale)` 计算（float32 截断语义，与 C++ 一致）；`silence_scale=1.0` 关闭；逐句执行。
- **句级流式**：`SynthesizeStream` 以句为单位产出（含每句 `ScaleSilence`），不是句内流式。
- **可覆盖项**：`WithModelFile`、`WithLexiconFile`、`WithTokensFile`、`WithRuleFSTs`（可改顺序或禁用规则）、`WithNoise`、`WithLengthScale`、`WithSpeed`、`WithSilenceScale`、`WithSpeakerID`、`WithSessionOptions`（如 `onnx.WithRandomSeed`）；单次合成 `WithSynthSpeed`、`WithSynthLengthScale`、`WithSynthNoise`、`WithSynthSilenceScale`（零值合法；`WithSynthLengthScale(<=0)` 报错）。前端测试/模型 smoke 门控见包 README。
- **验证**：前端与 kaldifst/sherpa 参考对照（如 `TestFSTNormalizationRuleMatrix` 98/98 字节一致等，详见包 README）；TTS 端到端与 ORT 零噪声 maxAbs 与性能见 [README](../README.md)、[tts/melotts/README.md](../tts/melotts/README.md)；本清单不重复全部数据。

### 2.2 `stt/sensevoice`（SenseVoice，显式模型适配）

- **固定输入/前端**：16 kHz 单声道；Kaldi 风格 80 维 fbank（25 ms 窗 / 10 ms 移、512 点 FFT、20–8000 Hz mel、预加重 0.97、Hamming、log(max(e, FLT_EPSILON))）；LFR(7,6) 得到 560 维；metadata CMVN `(x + neg_mean) * inv_stddev`；不做重采样/混音。
- **模型/解码约定**：输出 logits 形状 `[1, T+4, 25055]`；前 4 个解码 token 为 language/emotion/event/text_norm 查询字段，正文从第 5 个开始；CTC 贪心解码（去重/blank）；`ITN=false` 对应 `text_norm=15`（woitn），`ITN=true` 对应 `text_norm=14`（withitn）；正文 `<|...|>` 标签删除、`▁`→空格、TrimSpace；时间戳为近似 CTC 帧时间（约 60 ms 粒度）。
- **默认与选项**：`Model=auto`（优先 fp32，其次 int8）、`Language=auto`、`ITN=false`、`TokensFile=""`（默认 `<modelDir>/tokens.txt`）、`Options.Threads=0`（0=解释器默认 `GOMAXPROCS`；>0 通过 `onnx.WithKernelConfig` 设置 `KernelConfig.MaxThreads`；**当前包内没有 `WithMaxThreads` 选项函数**，请用 `Options.Threads` 或进程级 `GOMAXPROCS` 调参）。`TranscribeOptions` 可按次覆盖 `Language`/`ITN`（传入时 `ITN` 按字面值生效）；`TranscribeInt16` 按 `/32768` 转为 float32。
- **metadata 解析与校验**：`New` 读取 ONNX metadata，校验 `model_type=sense_voice_ctc`、LFR 窗口/步长、560 维 CMVN、语言与 ITN 的 token/embedding id、词表大小，并要求模型输入恰为 `x / x_length / language / text_norm`；Fun-ASR Nano 等其它模型被拒绝（`ErrUnsupportedModel`）。
- **精度/已知差异**：int8 体积更小但可能退化（英文 `gold`→`code`，fp32/FunASR 为 `gold`）；`Language` 是提示而非硬约束，实测强制 `zh` 可能比 `auto` 多识别尾部字，生产不建议开放非 auto 除非回归；与 FunASR 的 FSMN-VAD/dither 等差异见包 README。**N150 混合验证同一 2s 样本：现网 FunASR HTTP 返回 `开放时间`，纯 Go int8 返回 `开饭时间`（后端解码/截断边界差异，非协议 bug）；切 ASR 前必须做生产语料 CER/WER/关键词回归。** N150 最新（第七阶段）纯 Go ASR：2s 0.979s（RTF 0.490）、13.6s 6.141s（0.452）、42s 20.563s（0.490），文本全匹配；现网 Python FunASR（PyTorch，同一模型家族但精度/运行时不同）：2s 首次 2.834s（含懒加载；`开放时间`）、13.6s 1.429s、42s 4.729s（RTF≈0.11）；**Go 已实时但慢于 FunASR**，ASR 仅可有条件 go。
- **长音频**：`NewLongTranscriber(rec, vad.Config)` → `Transcribe`/`TranscribeInt16` → `LongResult{Result, Segments, Segmented}`；短音频/关闭分段与直接 `Transcribe` 一致；长文本智能拼接、`Tokens` 顺序拼接、时间戳为段起点+段内偏移；纯静音返回空文本。详见 [stt/vad/README.md](../stt/vad/README.md) 与 [stt/sensevoice/README.md](../stt/sensevoice/README.md)。
- **验证**：前端与 KNF/ORT 参考对照、feature 参考解码、fp32/int8 模型测试、metadata 测试；最新性能/内存见 [stt/sensevoice/PERF.md](../stt/sensevoice/PERF.md)。

### 2.3 `stt/vad`（Silero VAD v5 + 能量回退，独立可选包）

- **位置/触发**：显式调用 `vad.NewSegmenter`；`cmd/voice-api`、`cmd/wyoming-bridge` go ASR 默认接入；不修改通用运行时。
- **VAD 模型约定**：Silero VAD v5（2.2 MB，MIT，模型不在仓库，需外部提供并放到 `<sensevoice-dir>/vad/silero_vad.onnx` 或父目录 `vad/`；可 `DiscoverModelPath` 自动发现）；16 kHz 单声道；每帧输入 `[1,576]` = 前 64 样本 context + 当前 512 样本，state `[2,1,128]`，每帧用 `stateN` 回写；`sr` 传入 **int64 标量 16000**（本仓库解释器对 `shape [1]` 与标量的 `Equal`/`If` 广播行为与 ORT 有差异，会选错分支；标量 `sr` 规避该差异，潜在运行时 bug 待查）。
- **默认参数**：`MaxSegmentSeconds=10`（允许 2–15）、`VADThreshold=0.5`、`MergeGapSeconds=1.0`、`PadSeconds=0.25`、`SearchWindowSeconds=2.0`、`MinSegmentSeconds=1.0`、`EnergyRelThreshold=0.20`、`EnergyAbsFloor=0.0005`、`StrictVAD=false`、`Disabled=false`；短音频（≤10 s）原样单段、不跑 VAD；长静音跳过；无 overlap；输出样本区间 `[Start,End)`。
- **回退/关闭**：VAD 模型未配置/加载或推理失败（`StrictVAD=false`）时回退自适应 RMS 能量分段；`Disabled=true`、`-vad=false`、`-asr-vad=false` 关闭分段（整段识别，长音频内存风险自负）；`StrictVAD=true` 指定模型失败时报错。
- **影响/验证**：只影响分段边界，不改变 ASR 语义；分段边界可能个别词/空格差异（无 overlap，不保证覆盖长静音）；Silero 概率/分段与 ORT golden 对照、配置/回退/不变量测试见 [stt/vad/README.md](../stt/vad/README.md) 与 `stt/vad/vad_test.go`。

### 2.4 `cmd/voice-api`、`cmd/wyoming-bridge`（部署/协议适配，非内核特化）

- **定位**：两者是服务/协议适配层，不是通用运行时内核；`cmd/wyoming-bridge` 保留默认 HTTP 后端行为（`-tts-backend=http -asr-backend=http`，不加载模型），`=go` 时进程内调用 `tts/melotts`/`stt/sensevoice`；`cmd/voice-api` 提供 OpenAI 兼容端点（WAV、流式 raw PCM + `X-Audio-*`、16k mono 16-bit WAV 转写、`/health`）。生产当前仍为 HTTP 后端，**未切生产**。
- **N150 路径/配置**：MeloTTS 复用 `/opt/light-tts/models/vits-melo-tts-zh_en`；SenseVoice 目录 `/opt/asr-go/models/sensevoice`（`cmd/wyoming-bridge` 默认；`cmd/voice-api` 用 `-sensevoice-dir` 指定）；**N150 go/preview 部署配置默认以 int8 运行**（deploy 的 go/preview service 文件均显式 `-tts-backend=go -asr-backend=go -asr-model=int8`；**CLI 默认**：`voice-api -asr-model=auto`、`wyoming-bridge -asr-model=sensevoice`，go 模式等价 auto；N150 部署/预览按 int8 配置）。`cmd/voice-api`/`cmd/wyoming-bridge` 的 ASR 长音频默认 `-vad=true`/`-asr-vad=true`、`-vad-max-seconds=10`；`GOMEMLIMIT`/`GOMAXPROCS` 可调（N150 预览实测用 `GOMEMLIMIT=3GiB GOMAXPROCS=4`；service 文件另见 deploy）。
- **格式边界**：go ASR 只接受 16 kHz 单声道 16-bit；UI 非 WAV/44.1k/立体声/24-bit 等仍走 ffmpeg → 16k mono s16le（HTTP ASR 模式也仍走 ffmpeg）；`cmd/voice-api` 不重采样/混音；`stt/vad` 不含重采样/混音。这些是适配/部署限制，不是通用内核特化。
- **验证/参考**：`cmd/voice-api/README.md`、`cmd/wyoming-bridge/README.md`、[deploy/README.md](../cmd/wyoming-bridge/deploy/README.md) §5.1（N150 最新预览的完整 Wyoming 逐事件结果与 RSS）；N150 最新预览（SHA `1b49cb35…2fac51`）：ASR 已实时（RTF≈0.45–0.49）但比现网 Python FunASR 慢，TTS v00 RTF≈1.72 仍约 1.7x 实时，未切生产；纯 Go 2s 文本与 FunASR 不同（`开饭时间` vs `开放时间`）；**与现网 Python 同模型对比：Python TTS v00 0.696s（RTF≈0.68）/`。` 0.179s，Go 0.506/1.753s 约慢 2.8x/2.5x；Python ASR 42s 4.729s（RTF≈0.11）/13.6s 1.429s；当前 Python TTS/ASR 均比纯 Go 快；不是不同模型**。上一版二进制（`2c1af85b…`/`4d9e754c…`）并发/默认/混合测试见 deploy §5.1（最新二进制未重复）；更早 `8d7e…`/`0c5a…` 为历史；**go/no-go：不整体切双 go；ASR 有条件 go（先混合 `http TTS + go ASR`，需语料回归/保留 FunASR/回滚/VAD≤10s/MemoryHigh/MemoryMax/切换演练/多路 42s）；TTS no-go（RTF≈1.0 以内再评估）；回滚触发：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续<1GB、settings 被改；当前未切生产、未做生产切换/回滚演练**；`cmd/voice-api` 未在 N150 部署/验证。

### 2.5 `stt/sensevoice` 线程/进程调参

- `Options.Threads`：默认 0（解释器默认 `GOMAXPROCS`）；>0 时设置 `KernelConfig.MaxThreads`。当前包内没有 `WithMaxThreads` 函数；`TranscribeOptions` 也只覆盖 `Language`/`ITN`。
- 进程级 `GOMAXPROCS`：所有并行路径（包括 `MatMulInteger` 的 `UseParallelOps`/`MaxThreads`、conv 并行、SIMD epilogue 并行）默认受 `GOMAXPROCS` 约束；N150 预览使用 `GOMAXPROCS=4`，本机开发为 4 vCPU。
- `GOMEMLIMIT`：Go 软内存上限；N150 部署/预览用 `GOMEMLIMIT=3GiB`（预览/服务文件另见 deploy），仍需 cgroup `MemoryHigh/MemoryMax` 兜底；不是模型特化，属于部署调参。

## 三、未合入的模型特定实验与已放弃实验

| 项目 | 状态 | 说明 | 验证/结论 |
|---|---|---|---|
| `/sdp` 分支零乘剪枝 | **未合入运行时** | 针对 MeloTTS 中 `/sdp` 分支（约 2424/10680 节点）的零乘剪枝调研；离线输出一致；未在通用运行时按模型名/层名硬编码 | 离线输出一致；SIMD 收益在噪声范围内（默认约 5%）；**未合入**。若未来合入，必须作为显式可选、默认关闭并在本清单登记 + 补测试 |
| 8×8 / 4×24 GEMM 微内核 | **已放弃（通用性能实验）** | 与 4×16 微内核对比的通用 AVX2+FMA 形状实验；8×8/4×24 受 YMM 寄存器压力/广播次数影响更慢，未采用 | 本地微基准：4×16 > 4×8 > 8×8/4×24；见 `internal/ops/gemm_f32_simd_amd64.go` 注释与 `gemm_simd_avx2_16_bench_test.go`；不属于模型特化 |
| im2col 直写 packed B / 预打包权重（旧通用实验） | **已移除** | 曾在 SIMD+conv1d 尝试 im2col 直写 packed B/预打包权重；收益不稳定；TTS 第五阶段改为 tap 融合 conv1d 后已从代码移除 | 由 tap 融合替代（见上表）；当前 TTS v00 SIMD 564–584ms（阶段六 541–560ms）、maxAbs 3.6992e-6（阶段六 3.81e-6）；当前不再存在 |
| strided tap 路径（conv1d，stride!=1） | **已移除** | 曾尝试 stride!=1 的 tap 路径；短句更慢，已移除；当前仅 stride=1、group=1 dense conv 走 tap | 短句性能对比结论；当前 `conv1dF32Fast` 对 `stride!=1` 走旧 col+GEMM |
| **PGO 构建（Go 1.26.8 `-pgo`）** | **已试验，未采用** | 用 TTS v00 + ASR 13.6s CPU profile 合并；同一 SIMD harness 交替测量：TTS v00 普通 0.49–0.59s vs PGO 0.51–0.61s；ASR 13.6s 普通 1.68–1.85s vs PGO 1.78–1.88s；无稳定收益（热点是手写 archsimd 微内核，PGO 主要优化 Go 控制流/内联） | **不加入默认构建**；profile 不提交；harness 可保留在 work；见 [README](../README.md) 与 [CHANGELOG](CHANGELOG.zh-CN.md) |
| **6x16 tap 微内核（TTS 第六阶段试验）** | **已移除** | 在 tap 路径尝试 6 行×16 列微内核；本机实测比 4x16 慢约 9%，未保留 | 本机慢约 9%；已从代码移除；当前 4/2/1 行尾 |
| **2x32 / 4x32 tap 微内核（TTS 第六阶段试验）** | **未采用** | 在 tap 路径尝试更宽列微内核；未达到稳定收益，未采用 | 未合入；当前 4x16/4x8/4x4、2x16/2x8/2x4、1x16/1x8/1x4 |
| **binaryOp / Cast 分配优化（ASR 第四阶段候选）** | **未改/未采用** | 评估 `binaryOp`/Cast 减少临时分配；预估上限约 3–5%，风险/收益不划算 | **未改**；ASR 性能建议到此收尾；`matmulIntegerSIMD4Uint8` 53.9% flat/58.4% cum、int8 signed SIMD 未实现、binary/DynamicQuantize 各约 5% 为剩余 |

## 四、验证与维护

- **测试**：2026-12-24 第七阶段本轮验证，默认全量 `MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=... go test -count=1 ./...` 均 exit 0（STT 默认约 26.15s / SIMD 约 8.51s）；`stt/sensevoice`/`stt/vad`/`internal/ops`/race 在默认+SIMD 均通过（ASR agent 报告，见 [PERF.md](../stt/sensevoice/PERF.md)）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。新增/更新：`conv1d_tap_fastpath_test.go`（1×1 tap、行尾 4/2/1 行、窄尾）、`matmul_integer_test.go`（`TestMatMulIntegerSIMDBlockedAndTail`：`ctc_lo` 列块/列尾/1 行 SIMD）、`resize18_test.go`（Resize-19 `half_pixel_symmetric`）、`bitwise_types_test.go`、analysis 版本冲突测试。详细测试清单见 [README](../README.md) 的“测试与数据生成 / TTS / STT 测试”章节。
- **数值对照**：TTS 与 ORT 零噪声 v00 maxAbs 默认 8.77e-6 / 当前 SIMD 3.6992e-6；短文本 `。` **7.74e-8**、`a。` **7.31e-8**（本机 4 vCPU）；前端/FST 参考与 SenseVoice 特征/解码参考见包内 README/PERF；VAD 概率/分段与 ORT golden 对照见 `stt/vad` README。
- **N150 预览**：最新 SIMD 二进制（SHA `1b49cb35…2fac51`，default `23c6f05e…5607`，本轮未单独实测）结果：TTS `。` 0.506s、v00 1.753s（RTF≈1.72，仍约 1.7x 实时）、流式 1.855s；ASR 2s 0.979s（RTF 0.490）、13.6s 6.141s（0.452）、42s 20.563s（0.490），文本全匹配（42s 3× 逐字），FAILURES 0；RSS 1.996/2.402/3.122/3.412GB；无 OOM；**未切生产**。**与现网 Python 同模型对比**：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 0.506/1.753s 约慢 2.8x/2.5x；Python ASR 2s 首次 2.834s（含懒加载；`开放时间`）、13.6s 1.429s、42s 4.729s（RTF≈0.11）；Go int8 ONNX 与 Python FunASR 同模型家族但精度/运行时不同，Go 2s 0.979s（`开饭时间`）、13.6s 6.141s、42s 20.563s；**当前 Python TTS/ASR 均比纯 Go 快**。上一版二进制（`2c1af85b…`/`4d9e754c…`）并发/默认/混合测试见 deploy §5.1（最新二进制未重复）：SIMD 2TTS+2ASR 峰值 2.395GB/avail 4.57GB，42s+TTS 18.654s/3.045GB，默认 42s 33.260s/3.406GB；混合 `开放时间` vs `开饭时间`；更早 `8d7e…`/`0c5a…` 为历史。**go/no-go：不整体切双 go；ASR 有条件 go（先混合 `http TTS + go ASR`；需语料回归/保留 FunASR/回滚/VAD≤10s/MemoryHigh/MemoryMax/切换演练/多路 42s）；TTS no-go（RTF≈1.0 以内再评估）；回滚触发：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续<1GB、settings 被改；当前未切生产、未做生产切换/回滚演练。**
- **维护规则**：
  1. 新增/修改任何特化或调参（包括阈值、微内核形状、模型适配默认值、显式特化）时，同步更新本文件与 [CHANGELOG](CHANGELOG.zh-CN.md)，并运行相关测试/对照。
  2. 每季度或每次重大优化（新微内核、数据布局、模型/硬件变化）后复核调参是否仍有效；若失效则调整并记录证据。
  3. 若发现必须按模型名/层名分支的情况，先在本清单说明原因、范围、默认开关与回退，再合入；禁止在通用运行时静默硬编码。
  4. 未合入实验不写入“已落地”；若未来合入（例如 `/sdp` 剪枝），必须显式可选、默认关闭并登记。
