# C++/ORT 源码审计（2026-12-24）

## 范围与版本

- N150 实际轮子：**sherpa-onnx 2.0.4**、**onnxruntime 1.32.0**（`/opt/tts`）。
- 源码：`k2-fsa/sherpa-onnx` tag `v2.0.4`（commit `4d40f91e`）、`microsoft/onnxruntime` tag `v1.32.0`（commit `fab30a46`）。
- 证据来自源码、N150 实际二进制（`libonnxruntime.so`/provider 列表）与 ORT 导出优化图（10680→3822 节点）。

## 结论（与之前口头猜测的差异）

1. **没有 oneDNN**：N150 wheel 可用 provider 是 `CPUExecutionProvider` + `AzureExecutionProvider`；`libonnxruntime.so` 无 `dnnl::`/`mkldnn::` 符号，只有“oneDNN execution provider is not enabled in this build”提示。之前“C++ 用 oneDNN”的说法不成立。
2. **没有 Winograd/FFT 卷积**：`onnxruntime/core/providers/cpu` 与 `core/mlas` 里没有 Conv 的 Winograd；FFT 只出现在 `signal/dft.cc` 的 DFT 算子。之前把 Winograd/FFT 当成 C++ 实际优化方向不成立（它仍是纯算法候选，但工程/数值风险高）。
3. **TTS 的 Conv1d 实际走 NCHW（默认布局），不是 NCHWc/NHWC 快路径**：
   - `conv.h` 中 `channels_last_` 只在 `NhwcFusedConv` 时为 true；普通 `Conv`/`FusedConv` 为 false。
   - `nchwc_transformer.cc` 要求 Conv 权重 `dims_size() == 4`（2D）；TTS Conv1d 权重是 3D，跳过；N150 导出的优化图中 249 个 Conv 类节点仍是 `Conv 183 + FusedConv 66`，无 NCHWc/Nhwc 节点。
   - NCHW 分支 `conv.cc` 走 **im2col + `math::Gemm`**，最终调用 **MLAS SGEMM**（不是 `MlasConv` 直接卷积）。C++ TTS 的速度主要来自 MLAS 手写 AVX2/AVX512 SGEMM、打包/分块、OR线程池，不是 oneDNN/Winograd。
4. **线程池**：`sherpa-onnx/csrc/session.cc` 设置 `SetIntraOpNumThreads(4)`、`SetInterOpNumThreads(4)`；ORT 默认 `execution_mode=ORT_SEQUENTIAL`、`thread_pool_allow_spinning=true`；MLAS 内部通过 `MlasExecuteThreaded`/`MlasTrySimpleParallel` 并行 GEMM。Go 目前每算子用 goroutine + 原子动态任务；已做列块细粒度并行，仍不是同一套自旋持久池。
5. **内存规划确有其事**：ORT `SessionOptions` 默认 `enable_mem_pattern=true`、`enable_mem_reuse=true`、`enable_cpu_mem_arena=true`；sherpa 未关闭（只有显式 config 才关闭）。ORT 有分配规划/内存模式复用；我们第十五阶段的 `ReleaseSlots` 只是“最后使用后清引用”，还没做同尺寸 buffer 池/复用。这是真正可继续搬的方向。
6. **图优化**：ORT 默认 `TransformerLevel::MaxLevel`（ORT_ENABLE_ALL）；优化图节点数 10680→3822；融合出 `FusedConv 66`（支持 Relu/Sigmoid/Tanh/LeakyRelu/Clip 等）、`FusedMatMul 56`、`Gelu 24`、`LayerNormalization 62`。Go 已有 `fuseConvActivation`（含 LeakyRelu）、`fuseMatMulAddBias`、`fuseGELU`、`fuseLayerNorm` 等；差距不是“完全没融合”，而是具体节点覆盖/常量形状折叠深度。
7. **流式**：`offline-tts-vits-impl.h::GenerateInBatches` 在 `max_num_sentences=1` 时按句 `Process` 并每句回调；单句且 `x_size <= max_num_sentences` 时只 `Process` 一次、回调一次。C++/Python 也是**句子级流式**，不是句内流式；Go `SynthesizeStream` 语义一致。

## 真正值得继续做的

| 方向 | 依据 | 纯 Go 可行性 | 预期 |
|---|---|---|---|
| 内存规划再进一步：同尺寸 buffer 池/复用 | ORT 默认 mem pattern/mem reuse/CPU arena；Go 只有槽位释放 | 高，可基于 `ReleaseSlots` 扩展 | 内存再降，速度 1–3%，减少 GC/分配 |
| 自旋等待的持久 worker 池 + 成本阈值 | ORT spin 默认 true；MLAS 细粒度并行；Go 之前 channel 池无收益 | 中；需与当前列块任务配合重新 A/B | 有机会 2–5%，不保证 |
| 权重布局/缓存分块（tap/GEMM） | ORT Conv1d 实际是 im2col + MLAS SGEMM，MLAS 有打包/分块/手写 AVX2/AVX512；Go 是 5x16 直接 tap，权重原布局 | 中；可试预排权重/列块，但无法复制 MLAS 汇编质量 | 3–8%（需 N150 A/B） |
| 更多图折叠/死分支清理 | ORT 10680→3822；Go 已有主要融合但常量/Shape 折叠可能仍多 | 中 | 1–5% |

## 不应再归功于 C++ 的

- oneDNN（未启用）。
- Winograd/FFT 卷积（ORT CPU/MLAS 未用）。
- NCHWc 对 Conv1d 的加速（权重 3D 被跳过）。
- 句内流式（C++ 也是按句）。

## 现实判断

- 纯 Go 目前 1.22–1.28s（N150 v00）对 Python/C++ 约 0.7s。源码审计说明：**剩余差距主要是 MLAS 级别的 GEMM 内核质量 + 线程池/内存规划，而不是 oneDNN/Winograd 魔法**。
- 先做内存 buffer 复用和自旋持久池是低风险、可验证的；要追平 Python，仍需要接近 MLAS 的手写/汇编内核，或 INT8+VNNI，或 cgo/ORT；纯 fp32 Go 没有“再搬一个开关就 2x”的路径。
