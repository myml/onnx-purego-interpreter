# MeloTTS 模型图与量化/算法级优化可行性分析（只读分析）

- 日期：2026-12-24 20:23–20:35（Asia/Shanghai）
- 模型：`/root/n150/work/tts-model/model.onnx`（170,429,550 B，sha256 `bf30582e…`；与 N150/Python 同文件）
- 方法：`/root/n150/.venv-onnx/bin/python` + `onnx` 只读加载/静态 shape inference/静态扫描 + 现有 Go TTS CPU profile；**未运行模型推理、未跑图优化器、未操作 N150、未改仓库源码/文档**；临时脚本在 `/tmp`。
- 代表性形状：`v00`（`L=19, T=88`，输出 45,056 样本 = 512×T，1.0217 s @44.1 kHz）。FLOPs 为按权重/长度静态推算的 `2×MAC`；`T` 为解码帧数，`T = sum(dur_ceil)`。不保证实时，所有加速比均为估算/条件性结论。

## 0. 结论摘要

1. **计算高度集中在 Decoder 的 dense Conv**：v00 约 **60.94 GFLOPs**（Conv 58.96 G = 96.8%，ConvTranspose 1.98 G = 3.3%），其中 `/dec` **57.37 G（94.1%）**、`/flow` 3.31 G（5.4%）、`/enc_p` 0.23 G（0.4%）；Gemm 0 个，MatMul（注意力/线性）约 0.15 G（<0.5%）。**K=11 占 47.5% FLOPs、K=7 占 30.4%、K=3 占 13.3%**（三者 91.2%），全部主要在 `/dec`。
2. **权重与计算错位**：权重/常量共 **168.67 MB**（参数 42,158,044，文件 170.43 MB）；`/flow` 47.1% 权重但仅 5.4% FLOPs；`/dec` 34.4% 权重但 94.1% FLOPs；`/enc_p` 15.9% 权重但 0.4% FLOPs。**K=5 仅 flow 的 24 层（FFN，192↔768），却占 70.78 MB（42.0%）权重、仅 4.9% FLOPs**；K=11 30 层权重仅 23.05 MB 却是 47.5% FLOPs。降权重量化若只省带宽、不改计算，主要利好 `/flow`/`/enc_p` 的内存/加载，对总时长帮助有限；要缩短推理必须打 **decoder K=11/7/3 的计算**。
3. **当前瓶颈**：本机 stage8 profile（v00 450 ms 合成；profile 531.9 ms / 1.09 s CPU 样本，宿主有 TTS 任务干扰）中，融合 tap 核 `conv1dTap5x16F32` **flat 61.5% / cum 72.5%**（含 `BroadcastFloat32x8` 10.1%）；`Pad` 3.7% flat/4.6% cum；`microKernel4x16SIMD` 1.8%、ConvTranspose ~1.8%、binaryOp/LeakyRelu/GC 等各约 1–4%。**注意 `conv1dTap5x16F32` 是 5 个输出通道 ×16 个空间位置，不是 K=5**；K 由同一 tap 核内部处理。
4. **图优化剩余空间小**：Go 运行时默认已执行 `materialize_constants`（4,497 个 Constant → initializer）、`fold_constants`（`Add/Sub/Mul/Div/Cast/Reshape/Transpose/Squeeze/Unsqueeze/Flatten/Concat/Shape/Gather/Slice`）、`fuse_pad_conv`、`fuse_layer_norm`、`fuse_conv_activation`、`simplify_transposes`、`eliminate_dead_nodes` 等；静态可折叠的 995 个非 Constant 节点中约 778 个属于现有 `foldableOps`，其余 217 个（`ConstantOfShape` 216 + `Exp` 1）才是运行时尚未覆盖的。剩余的 303 个同类型 Cast、1 个单输入 Concat、动态 `Pad`/`Shape`/`Reshape` 等清理合计预计 **≤1.05–1.15×**，不能提供 2×。`/sdp` 死分支（2,424 节点、2.42 MB、0.022 GFLOPs）此前已离线验证输出一致但收益小，**不重复推荐**。
5. **量化/低精度**：Go 1.26 `simd/archsimd` **没有 VNNI（`VPDPBUSD`/`VPDPWSSD`）封装**，但已有 AVX2 的 **`Uint8x32.DotProductPairsSaturated(Int8x32)→Int16x16`（VPMADDUBSW）** 和 **`Int16x16.DotProductPairs→Int32x8`（VPMADDWD）**；VPMADDUBSW 有 int16 饱和，做 8-bit×8-bit 无损点积必须让某一操作数满足 7-bit 范围（如权重 [-64,63]）或拆成两次低半区/高半区（成本约翻倍）。Go 1.26 汇编器经 `/tmp` 最小测试**支持** `VPDPBUSD`/`VPDPWSSD` 指令（仅汇编通过，未在 N150 执行），因此 VNNI 可用自写 Go asm + CPU feature gate 实现，但偏离当前 archsimd-only 风格。
6. **判断**：F16/权重打包/图清理/并行/算法缓存均没有 2× 空间；**唯一有 2× 潜力的是 decoder 的 INT8 W8A8 计算路径**，且 AVX2 7-bit 方案现实预期约 **1.3–1.5× 整体**，只有 VNNI（自写 asm）且质量过关才可能接近 1.6–2.1×。先做“质量门禁 + scratch microkernel”的**有界 PoC**；**不保证实时**，更不保证达到 Python 0.696 s。

## 1. 图规模、算子与权重/常量

- IR 8 / opset 18 / PyTorch 2.3.1 导出；**10,680 节点、683 initializers、50 种算子、42,158,044 参数**；7 输入（`x,x_lengths,tones,sid,noise_scale,length_scale,noise_scale_w`）、1 输出（`y[N,S,T]`）；metadata：`sample_rate=44100, add_blank=1, n_speakers=1, speaker_id=1`，`bert_dim=1024` 为遗留字段（图无 BERT 输入）。
- 权重/常量：initializer **168,632,176 B** + Constant 节点值 **39,492 B** = **168,671,668 B**（文件 170,429,550 B，差值主要为 protobuf/节点名等）；Constant 本身仅 39 KB，**4,497 个 Constant 节点是形状/标量/控制参数，不是大权重**。

**算子次数 Top（全部 50 种；节选）**

| 算子 | 次数 | 算子 | 次数 | 算子 | 次数 |
|---|---:|---|---:|---|---:|
| Constant | 4,497 | Shape | 504 | Conv | **249** |
| Unsqueeze | 881 | Transpose | 388 | ConstantOfShape | 246 |
| Concat | 543 | Gather | 383 | Sub | 216 |
| Reshape | 525 | Mul | 371 | Pad | 154 |
| Cast | 314 | Slice | 310 | ConvTranspose | **5** |
| Add | 285 | Expand | 93 | MatMul | **79** |
| LeakyRelu | 86 | Where | 80 | Equal | 64 |
| LayerNormalization | 62 | Div | 59 | Erf | 24 |

无 `Gemm`、无 `Identity`、无 Resize/GridSample/DeformConv/QDQ；`RandomNormalLike` 2 个（一个在 `/sdp` 死分支，一个是必要的 prior 噪声）。

**权重/常量按消费算子（唯一 tensor 字节，按首消费者归属）**

| 算子 | 字节 | 占比 | tensor 数 |
|---|---:|---:|---:|
| Conv | 156.29 MB | 92.7% | 497 |
| ConvTranspose | 10.77 MB | 6.4% | 10 |
| MatMul | 0.98 MB | 0.6% | 5 |
| Gather | 0.36 MB | 0.2% | 340 |
| Pad | 0.12 MB | 0.07% | 42 |
| LayerNormalization | 0.10 MB | 0.06% | 124 |
| 其他（Concat/Slice/Unsqueeze/Reshape/Add/Sub/Mul 等） | <0.05 MB | <0.1% | — |
| **合计（initializer+Constant）** | **168.67 MB** | 100% | — |

最大权重：`/dec/ups.0/ConvTranspose` 8.39 MB；`/flow/flows.{0,2,4,6}/enc/ffn_layers.{0,1,2}/conv_{1,2}` 共 24 个权重，每个 2.95 MB，合计 **70.78 MB**。

**按模块的节点 / 权重 / FLOPs**

| 模块 | 节点（占比） | 权重 MB（占比） | Conv+ConvTranspose GFLOPs（占比） | 说明 |
|---|---:|---:|---:|---|
| `/dec` | 251（2.4%） | 58.08（34.4%） | **57.365（94.1%）** | HiFi-GAN 解码器，计算核心 |
| `/flow` | 4,749（44.5%） | 79.47（47.1%） | 3.310（5.4%） | 4 个 flow 块；K=5 FFN 权重最大 |
| `/enc_p` | 2,371（22.2%） | 26.85（15.9%） | 0.230（0.4%） | TextEncoder，节点多、计算少 |
| `/sdp` | 2,424（22.7%） | 2.42（1.4%） | 0.022（~0.04%） | **×0 死分支** |
| `/dp` | 17（0.2%） | 1.58（0.9%） | 0.015（0.02%） | DurationPredictor |
| `/emb_g` | 2（0.02%） | 0.26（0.15%） | 0 | speaker embedding |
| root/共享 | 866（8.1%） | ~0 | 0 | 形状/掩码/拼接等 |

**FLOPs 随长度缩放（Conv+ConvTranspose；v00 L=19,T=88）**

`FLOPs ≈ 0.689 × T + 0.014 × L` GFLOPs（2×MAC；T 为解码帧数）：
- v00 `L=19,T=88` → **60.94 GFLOPs**（T 部分 60.67，L 部分 0.27）
- v14 `L=11,T=58` → 40.14 GFLOPs；v07 `L=47,T=197` → 136.49 GFLOPs
- 即 **T（音频长度/时长）决定成本**；decoder+flow 随 T 线性增长；encoder/dp/sdp 几乎可忽略。

**K=1/3/5/7/11 的层分布（含 ConvTranspose 的 K=2/8/16）**

| K | 总层数 | 按模块分布 | FLOPs G（占比） | 权重 W MB（占比*） |
|---:|---:|---|---:|---:|
| 1 | 107 | dec 1, flow 56, enc_p 27, sdp 21, dp 2 | 0.434（0.7%） | 15.93（9.4%） |
| 2 | 2 | dec ConvTranspose ups.3/4 | 0.138（0.2%） | 0.02 |
| 3 | 56 | **dec 30**, enc_p 12, sdp 12, dp 2 | 8.083（13.3%） | 28.92（17.1%） |
| 5 | 24 | **flow 24**（192↔768 FFN） | 2.973（4.9%） | **70.78（42.0%）** |
| 7 | 32 | **dec 32**（含 conv_pre/conv_post） | 18.540（30.4%） | 17.42（10.3%） |
| 8 | 1 | dec ConvTranspose ups.2 | 0.738（1.2%） | 0.26 |
| 11 | 30 | **dec 30** | **28.928（47.5%）** | 23.05（13.7%） |
| 16 | 2 | dec ConvTranspose ups.0/1 | 1.107（1.8%） | 10.49（6.2%） |

\* 权重 W 不含 bias；总 W 166.87 MB + bias/非 Conv 权重 ~1.80 MB = 168.67 MB。Conv 共 249 层（K=1/3/5/7/11 分别为 107/56/24/32/30）；ConvTranspose 5 层（K=16,16,8,2,2，stride 8,8,2,2,2，乘积 512）。

**Decoder 按输出长度（阶段）**

| 输出长度 | 层数 | FLOPs G（占总） | 权重 MB |
|---:|---:|---:|---:|
| 88（T） | 2（conv_pre/cond） | 0.144（0.2%） | 3.28 |
| 704（8T） | 19（含 ups.0） | 11.996（19.7%） | 41.42 |
| 5,632（64T） | 19（含 ups.1） | **23.991（39.4%）** | 10.35 |
| 11,264（128T） | 19（含 ups.2） | 12.365（20.3%） | 2.33 |
| 22,528（256T） | 19（含 ups.3） | 5.906（9.7%） | 0.53 |
| 45,056（512T） | 20（含 ups.4/conv_post） | 2.963（4.9%） | 0.13 |
| 合计 | 98 | **57.365（94.1%）** | 58.04 |

计算最重的是 **128/256 通道、长度 704/5,632 的中段 resblocks（K=11/7/3）**；不是最终 45k 长度的 16 通道层（仅 4.9%）。  
MatMul：79 个（18 个 attention 层×4 + 5 个 spk_emb_linear + 2 个 root prior MatMul）；按 `2·S²·192` 上界估算 v00 总量约 **0.15 GFLOPs（<0.5%）**，权重仅 0.98 MB；Gemm 0。LayerNorm/Softmax/Erf/elementwise 等 FLOPs 更小；**Conv+ConvTranspose 占算术量 ≈99.5%**。

## 2. 静态空操作 / 常量折叠 / 图优化扫描

> 不运行优化器；以下为原始 ONNX 静态扫描。Go 运行时默认优化管线已包含：`materialize_constants`、`fold_constants`（`foldableOps={Add,Sub,Mul,Div,Cast,Reshape,Transpose,Squeeze,Unsqueeze,Flatten,Concat,Shape,Gather,Slice}`，元素上限 1M）、`fuse_pad_conv`、`eliminate_dropout`、`eliminate_identity`、`fuse_layer_norm`、`fuse_rms_norm`、`fuse_hardswish`、`fuse_conv_add_bias`、`fuse_conv_batchnorm`、`fuse_conv_activation`、`fuse_matmul_add_bias`、`fuse_mul_add_affine`、`fuse_gelu`、`fuse_conv_silu`、`fuse_conv_affine`、`simplify_transposes`、`eliminate_dead_nodes`。MeloTTS 使用默认 Session（未设 `NoOptimize`）。**因此不能把原始 10,680 节点当作可执行节点来估算收益。**

| 类别 | 静态发现 | 说明 / 运行时是否已处理 |
|---|---:|---|
| Constant 节点 | 4,497（39 KB） | `materialize_constants` 已转 initializer；不是逐次执行开销 |
| 同类型 `Cast` | **303 / 314**：int64→int64 284、bool→bool 18、float→float 1；模块 flow 168、enc_p 85、sdp 46、root 4 | 纯 no-op；`fold_constants` 仅在输入全为 initializer 时折叠，动态 shape 上的 int64 Cast 可能残留；opCast 在 profile 不显著，清理价值低（≤1–2%） |
| `Transpose` 恒等/逆对 | 388 个中恒等 0、相邻逆对 0 | 无静态恒等；`simplify_transposes` 已做结构简化 |
| 单输入 `Concat` / 单输出 `Split` | 1 / 0 | 仅 root `/Concat_4` 1 个；可忽略 |
| `Reshape` | 525；常量目标形状 351、动态目标 174；**静态 no-op 0** | 无静态同形；动态 Reshape 多为 shape 重排（metadata 操作） |
| `Shape` | 504；输入形状静态 **152**（enc 30、sdp 60、flow 60、root 2）、动态 352 | 静态部分在输入为 initializer 时可由 `fold_constants` 折叠；动态 $L/T$ 形状不可静态折叠 |
| `Pad` | 154；全部 `mode=constant`；**所有 pads 输入均非常量**；all-zero pads 0；模块 enc 48、flow 96、sdp 9、root 1 | 无法静态消除；`fuse_pad_conv` 仅覆盖 Pad→Conv 模式；profile 中 `opPad` **3.7% flat / 4.6% cum**，是真实但有限的运行时开销 |
| `ConstantOfShape` | 246；64 个形状输入直接为常量；静态传播后 **216** 个可折叠 | **不在现有 `foldableOps`**；是运行时未覆盖的主要折叠候选（多用于零/一 mask），但 CPU 占比小；折叠收益主要减节点/分配 |
| 静态常量可折叠非 Constant 节点（保守传播上界） | **995** | 按 op：ConstantOfShape 216、Shape 152、Reshape 128、Gather 90、Sub 90、Concat 64、Slice 64、Transpose 64、Cast 64、Mul 62、Exp 1；按模块：flow 492、enc_p 246、sdp 244、root 13。其中 778 在现有 `foldableOps`，217（ConstantOfShape+Exp）不在；**实际已折叠量需看编译后 plan（本轮未跑）** |
| `/sdp` 死分支 | 2,424 节点（22.7%）、2.42 MB、0.022 GFLOPs（0.04%） | 由 `sdp_ratio=0` 常量乘 0；离线剪枝输出一致，但此前已验证收益小未采用，**本轮不重复推荐** |
| `RandomNormalLike` | 2 | `/sdp` 内 1 个随死分支可删；prior 噪声 1 个是必需随机源，不能删；生成成本很小 |
| 注意力 mask / `Where`/`Equal` | Where 80、Equal 64、NonZero 21、ScatterND 31；`Pad`/`Expand` | 掩码依赖动态 `x_lengths/L/T`；单句无 padding 时语义上很多 mask 恒 1，但静态无法证明；需谨慎的运行时特化，收益小、风险高 |
| `Identity` / Reshape 恒等 / Pad 全零 | 0 / 0 / 0 | 无可删除的空操作 |

**图优化判断**：运行时已把 Constant 物化、常见常量子图折叠、LayerNorm/激活/归一化等融合；静态扫描能看到的主要剩余是 `ConstantOfShape` 216、同类型 Cast 303、动态 `Pad` 的处理开销，以及 `/sdp` 死分支（已知收益小）。**图优化单独预计 ≤1.05–1.15×，不是 1.444→0.696 s 的路径**。

## 3. 路径评估

### 3.1 当前性能边界（用于 Amdahl 估算）

- 本机 TTS v00 SIMD 合成 **450 ms**（`tts8_v00_simd.log`，450.011 ms/45056 样本）；stage8 profile：**531.87 ms wall / 1.09 s CPU 样本**（宿主有 TTS 协作任务，仅作结构参考）。
- Profile CPU 结构：tap 族 `conv1dTap5x16F32` **flat 61.5% / cum 72.5%**（其中 BroadcastFloat32x8 10.1%、StoreSlice 3.7%、LoadFloat32x8 1.8% 分散计入/邻近）；`Pad` 3.7% flat/4.6% cum；`microKernel4x16SIMD` 1.8%；ConvTranspose ~1.8%；opMul 2.75% cum、binaryOp 1.8%；LeakyRelu ~0.9%；GC/scan ~3.7%；主 goroutine/串行 op 调度约 13% CPU 样本（0.14/1.09 s），并行 conv worker 约 79%。
- 有效吞吐（按 60.94 GFLOPs / wall 粗算）：本机 Go 450 ms ≈ **135 GFLOP/s**（4 核 AVX2 fp32）；N150 Go 1.444 s ≈ **42 GFLOP/s**；Python 0.696 s ≈ **87.5 GFLOP/s**。N150 比 Python 慢约 **2.08×**。
- Amdahl（以 tap ~72.5% CPU 为可加速部分，其余 27.5% 不变）：tap 1.5× → 整体 ~1.32×；tap 2× → ~1.57×；tap 3× → ~1.93×。**要整体 2×，需 tap 约 3.2×（或同时削减其他部分）**；纯 fp32 tap 已在本机接近 5×16 内核下限（lead 判断），不再重复 8×8/4×24/6×16/PGO/低 OC 列拆分等已失败路线。

### 3.2 INT8 量化（W8A8 / weight-only）

**目标优先级**：`/dec` 94.1% FLOPs，其中 K=11/7/3 共 **91.2% 总 FLOPs**；只量化 decoder 的 dense conv 已覆盖绝大部分计算。`/flow` 权重最大（K=5 70.78 MB）但仅 4.9% FLOPs，`/enc_p` 权重 26.85 MB 仅 0.4% FLOPs；**先量化 flow/enc 收益主要在内存/加载，不在时长**。

**Go 1.26 archsimd 实际可用的指令**（核查 `$GOROOT/src/simd/archsimd/ops_amd64.go`）：
- `Uint8x32.DotProductPairsSaturated(Int8x32) Int16x16` = **VPMADDUBSW**（AVX2；**饱和**到 int16）。
- `Int16x16.DotProductPairs(Int16x16) Int32x8` = **VPMADDWD**（AVX2；精确 int32 累加）。
- **没有** `VPDPBUSD`/`VPDPWSSD`（VNNI）或 `VPMADDUBSW` 的非饱和版本；`Uint8/Uint16.Mul` 可用但与 ASR 的 uint8 路径一样需宽化，效率低于 VPMADDUBSW 路径。
- Go 1.26 汇编器可接受 `VPDPBUSD`/`VPDPWSSD`（`/tmp` 最小汇编测试通过，未执行/N150 验证）；若允许自写 Go asm + CPUID/feature gate，可走 N150 AVX-VNNI。

**饱和约束与可行方案**：
- VPMADDUBSW 对两个 `u8×s8` 乘积求和并饱和 int16。取值 `A∈[0,255], W∈[-128,127]` 时，两个乘积之和可达 ±65,280，会溢出 int16。
- **精确且单遍**的条件：任一操作数限制在 7-bit，例如权重 `[-64,63]`（此时 `2×255×64=32,640 < 32,767`）或激活 `[0,127]`+权重 `[-128,127]`（`2×127×128=32,512`）。这牺牲 1 bit 精度（或需非对称缩放），**VITS 音频质量风险高**。
- **精确 8-bit** 需拆分：如权重拆高低 4-bit/激活 8-bit，或激活拆高低 4-bit/权重 8-bit，做两遍 VPMADDUBSW+VPMADDWD 合并；指令数约翻倍，吞吐退化为接近 fp32，不值得。
- 或先 `Uint8→Int16`/`Int8→Int16` 宽化再 `Int16.Mul`+宽化（类似 ASR uint8 内核），指令数更多；不如 VPMADDUBSW。
- VNNI（`VPDPBUSD`）无饱和、单指令完成字节点积；N150 支持 AVX-VNNI，但 Go 1.26 archsimd 无封装；自写 Go asm 是唯一解锁路径，需 build tag/CPU feature fallback，且维护成本高。

**加速估算（条件性，需 microbench 验证，不保证）**

| 方案 | 机制/约束 | tap 相对当前 fp32 | 整体估算（Amdahl ~72.5% tap） | 质量风险 | 结论 |
|---|---|---:|---:|---|---|
| Weight-only int8（W8A32） | 权重 int8+scale，反量化后 fp32 FMA；只省权重带宽/Broadcast | ~1.0–1.15× | ~1.02–1.08× | 低–中（权重舍入） | 没有计算收益，不值做 |
| AVX2 W8A8 精确 7-bit（VPMADDUBSW+VPMADDWD） | 7-bit 权重或 7-bit 激活；archsimd 直接可用，无需 asm | 约 1.4–1.8× | **约 1.25–1.45×** | **高**（7-bit 精度/激活校准） | 可作 PoC，但难到 2× |
| AVX2 W8A8 精确 8-bit 拆分/宽化 | 两遍或 16-bit 宽化 | 约 1.1–1.4× | ~1.05–1.25× | 中（8-bit 量化本身） | 性价比低 |
| VNNI W8A8（VPDPBUSD，自写 Go asm） | 8-bit×8-bit 无饱和 int32；N150 AVX-VNNI；Go 1.26 需自己写 asm/fature gate | 约 2–3.5×（乐观） | **约 1.5–2.1×**（乐观，含量化/反量化开销后更低） | **高**（decoder 波形对量化敏感） | 唯一有可能接近 2× 的路径；有界 PoC 值得，前提是质量过关 |
| 现有 `model.int8.onnx` | opset13/IR7，12,763 节点，53.5 MB；`ConvInteger` 249 + `DynamicQuantizeLinear` 201 + 大量 Mul/Add 重定量 | — | — | 未评估 | 旧动态量化导出；N150 历史实测 RTF 2.307（**更慢**）；不是新 PoC 的速度/质量依据，仅可考虑作为离线质量粗探针 |

**实现成本/风险要点（若做 decoder int8）**：
- 需增加逐层激活量化（u8，非对称 zero-point 或对称）、per-output-channel 权重 scale、int32 累加 + 修正/反量化、残差/LeakyReLU 路径的量化融合；不能在单个 conv 内简单替换，否则 Q/DQ 与残差会引入误差。
- Decoder 残差块（`x + conv2(LeakyReLU(conv1(LeakyReLU(x))))`）与最终 `Tanh` 对量化敏感；建议先只量化 **decoder K=11/7 dense conv（78% FLOPs）**，保留 flow/attention、K=3/ConvTranspose、输出层 fp32；进一步再试全部 decoder。
- **质量评估不能只看波形 maxAbs/RMS**：需固定噪声（`WithSynthNoise`/固定 seed 向量 v00–v19），比较 log-mel/MCD、F0/RMS/削波、ASR CER/WER（SenseVoice/sherpa 对合成音频）、speaker embedding（若可用）、人工听感/MOS；至少中英多句、长短句、男女声/音高；任一指标显著退化就停止。语音若出现金属音/沙哑/漏字/节奏漂移，波形 RMS 很小也无意义。
- **PoC 顺序建议**：先用 ORT 对 opset18 导出做 W8A8 PTQ（或直接用旧 int8 模型粗听），通过质量门禁后再投入 Go 内核；内核先做 scratch microbench（不在仓库）验证 N150 实际 tap 加速；若 AVX2 7-bit 不足 1.6× tap 且不允许 VNNI asm，则停止。**不保证实时**。

### 3.3 F16/F16C 与权重打包/缓存

- **F16/F16C**：N150 支持 F16C（`VCVTPH2PS` 转换），但 Go 1.26 `archsimd` 没有 FP16 算术/F16C 转换封装，也没有原生 FP16 FMA（AVX512-FP16 不在 N150）；F16 权重只能“半精度存储 → 转换回 fp32 → fp32 FMA”，FMA 指令数与累加精度不变。当前 profile 中权重标量 Broadcast 约 10% CPU、向量 X Load 1.8%；即使权重带宽/广播减半，理论上限也只有几个百分点（整体约 **1.02–1.08×**），转换/提取 lane 开销还会吃掉收益；F16 激活则每步需转换，更慢。权重舍入的质量风险虽通常小于 int8，但收益不值得单独一轮。
- **权重打包/缓存**：当前 `conv1dF32FusedTapGemm` 直接使用原始 `[OC][C][K]` 布局，无每次调用的权重重排；每 (ic,k) 做 5 个标量权重 Broadcast + 2 个 X 向量 Load，供 5 行×16 位置=80 MAC。减少 Broadcast 需要增大每权重覆盖位置/行数（受 AVX2 16 个 YMM 限制）或改为 OC 向量×空间位置微内核（即已失败的 8×8/4×24/6×16 家族）；把权重预广播成向量会使权重体积/流量放大 8–16×（170 MB → 1.4–2.7 GB），不可行；权重转置/分块若改变微内核，属于已失败路线。**打包/缓存无法单独带来 1.2×+**。
- 结论：F16/打包/缓存均不解决 61.5% flat 的 FMA 计算；**不推荐作为下一轮主方向**。

### 3.4 图优化之外的算法/并行

- **GOMAXPROCS/线程**：当前默认 4（本机 `nproc=4`，N150 4 核）；4 个 worker 已用于按输出行组并行；提高线程数在 4 核上无收益；persistent worker 池最多减少每层 goroutine 创建/同步（249 层，估计 **<5%**，非 1.2×）。
- **按句切分**：`Synthesize`/`SynthesizeStream` 当前按句**串行**调用 `runSentence`；多句文本时各句已用满 4 worker，并行句子不会增加总吞吐（反而争抢核心）；短句/低 OC 阶段并行度不足时，多句流水最多约 1.1–1.3× 吞吐，对单句 v00 无帮助；且改变输出顺序/内存峰值。
- **缓存**：encoder+duration 只占 0.4% FLOPs（L 部分），缓存 `enc/logw/T` 对总时长无意义；prior/flow/decoder 依赖随机 prior 噪声（必需随机性），每次结果不同，不能缓存音频；仅对**完全相同文本+噪声+参数**的重复请求可缓存最终音频（命中率未知，不是通用加速）。
- **负载不均**：decoder 小 OC 阶段（OC=16/32/64）按 5 行分组，存在尾组/波次不均（估算可浪费 decoder FLOPs 约 5–10%，整体约数个百分点）；但 lead 已明确“低 OC 列拆分”失败不重复，此项不建议再作为主方向。
- **有效并行**：本机 stage8 平均约 2.05 核（宿主有 TTS 任务，不能当 N150 并行效率）；N150/Python 0.696 s 已是 4 线程；Go 1.444 s 差距主要不是线程数，而是 tap 内核每周期算力/指令效率（VNNI/寄存器分块）。
- 结论：并行/算法缓存对单句 v00 **很难超过 1.1–1.2×**，非 2× 路径；可作为低风险小改动（persistent worker）观察。

## 4. 推荐下一轮（1–2 个，明确不保证实时）

### 推荐 1（唯一有 2× 潜力的方向）：Decoder 专项 INT8 W8A8 有界 PoC

1. **先做质量门禁（不写 Go 内核）**：用现有固定噪声向量/ORT 对 opset18 模型做 W8A8 PTQ（或先用现有 `model.int8.onnx` 粗听），比较 fp32：log-mel/MCD、F0/RMS/削波、ASR CER/WER、speaker embedding/听感；先只量化 decoder K=11/7（或 K=11/7/3）dense conv，flow/attention/输出层保持 fp32。**质量不通过就停止，不做后续工程**。
2. **再测内核（scratch，不进仓库）**：对比 (a) archsimd AVX2 精确 7-bit（VPMADDUBSW+VPMADDWD，无需 asm）与 (b) 自写 Go asm VNNI（`VPDPBUSD`，需 CPU feature fallback；N150 有 AVX-VNNI，但需 lead 允许/实测）。目标：N150/local 上 tap 达到 ≥2×；若 AVX2 只能到 ~1.4–1.6× tap 且不允许 asm，则整体仅约 1.25–1.45×，**应停止并接受不实时**。
3. **预期**：AVX2 方案整体约 **1.25–1.45×**；VNNI asm 乐观约 **1.5–2.1×**（含量化/反量化/残差开销后更低）；**不保证达到 1.444 s → 0.696 s 的 2.08×，也不保证实时**；若实时是硬指标，备选仍是 sherpa-onnx/ORT/C++ 推理（产品决策，不是本轮纯 Go 内核问题）。

### 推荐 2（可选、低风险、仅作捆绑/顺带）：剩余图/调度小清理

- 删除 303 个同类型 `Cast`（低风险；CPU 收益小）；把 `ConstantOfShape` 加入常量折叠/提升（216 个；注意输出上限/mask 复用）；优化 `Pad` 快速路径（profile 4.6% cum；不能静态消除）；评估 persistent worker（<5%）。
- 合计预计 **1.05–1.15×**，**不构成 1.2×+ 的独立方向**，不应为此单独排一轮；`/sdp` 剪枝（2,424 节点/2.42 MB/0.022 GFLOPs，输出一致但收益小）**不再重复**。
- **不建议**：F16/F16C、权重打包预广播、weight-only int8、继续 fp32 tap 微内核变体（8×8/4×24/6×16/PGO/低 OC 列拆分）、GOMAXPROCS/句子并行/编码器缓存作为 2× 方案。

## 5. 方法与局限

- FLOPs 按 v00 `L=19,T=88` 的静态权重/长度关系估算（Conv: `2·OC·(IC/G)·K·Lout`；ConvTranspose: `2·IC·(OC/G)·K·Lin`；ConvTranspose 按输入长度计 MAC），未计 bias/激活/量化操作；MatMul 用 attention 形状上界估算约 0.15 G；其他算子量级更小。T 随音频时长线性增长（`0.689 GFLOPs/帧`），长文本成本按 T 线性放大；attention 为 T² 项但当前量级 <0.5%。
- 图统计为原始 ONNX 静态结果；Go 运行时在加载时已做 materialize/fold/fuse/DCE，**实际已折叠/融合的数量本轮未运行优化器确认**；995 为保守静态传播上界，不能直接当作可省时间。
- TTS profile 取自本机 `tts16_stage8_final.cpu.prof`（2026-12-24 20:13，宿主存在协作用 TTS 任务）；耗时仅用于热点结构/Amdahl 估算，非 clean 基准；N150 数字（v00 1.444 s、Python 0.696 s）来自 lead，本报告未操作 N150。
- 量化加速比是架构/指令级估算，未做 microbenchmark/未生成量化模型/未听音；质量风险未实测；**是否值得 PoC 的结论是“可以做有界 PoC，但只在质量门禁通过且 VNNI/AVX2 实测达标后继续”**，不代表已证明可达实时。
- 现有旧 `model.int8.onnx` 的 N150 RTF 2.307 来自此前报告，本轮未复测；旧图与当前 fp32 `model.onnx` 不同（opset13 动态量化、12,763 节点），不能直接作为新方案依据。

## 6. 产出与复现

- 本报告：`/root/n150/work/tts-graph-analysis.md`（本轮唯一写入的 work 文件；**未改仓库源码/文档，未 commit，未操作 N150，未运行大模型/未跑优化器**）。
- 临时只读分析脚本：`/tmp/tts_graph1.py`（权重/常量/Conv 属性，输出 `/tmp/tts_graph1.out`）、`/tmp/tts_flops.py`（形状/FLOPs，输出 `/tmp/tts_flops.out`）、`/tmp/tts_scan.py`（空操作/常量折叠扫描，输出 `/tmp/tts_scan.out`）、`/tmp/tts_shape_probe.py`（ONNX shape inference 探查）、`/tmp/tts_mm_probe.py`（MatMul 结构）、`/tmp/vnni_test/vnni.s`（仅 Go 汇编器指令支持测试）。
- 现有 profile：`/root/n150/work/simd-poc/tts16_stage8_final.cpu.prof`、日志 `/root/n150/work/simd-poc/tts8_v00_simd.log`；现有分析：`/root/n150/work/tts-analysis.md`、`simd-design.md`。
