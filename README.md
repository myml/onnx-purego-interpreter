[English](README_EN.md) | [日本語](README_JA.md) | **中文**

# ONNX Pure Go Interpreter

[![Go](https://img.shields.io/badge/Go-1.26+-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)<br>
一个无 cgo、默认无汇编、无原生依赖的纯 Go ONNX 推理包（最热 5x16 卷积内核可选 AVX2+FMA Go 汇编，仅 SIMD 构建启用）。

> [!IMPORTANT]
> 本库为纯 Go 实现：默认构建为纯 Go 标量实现；SIMD P0 已落地，但仅 `GOEXPERIMENT=simd` + amd64 + AVX2/FMA 时启用（P1/完整接线待做，见“当前进展”）。<br>
> 因此，与 ONNX Runtime 相比，推理性能通常慢 5～30 倍（具体取决于模型与硬件）。<br>
> 此外，已验证的模型数量有限，不少模型可能无法运行。TTS 典型长文本吞吐已快于实时、ASR 吞吐也快于实时，但二者模型本身均非流式，且正式质量/稳定性验收仍在进行，详见“当前状态”。
>
> 主要适用场景：
> - 小规模模型的推理
> - 需要交叉编译的环境（不支持 cgo 的环境、WASM 等）
> - ONNX 图的分析、可视化与优化验证
> - 教学与验证用途（理解 ONNX 的运行机制、调试等）
>
> 不适合中大规模模型推理，也不适合对高吞吐、低延迟有要求的实际生产场景；<br>
> 本库不以替代 ONNX Runtime 为目标。

## 当前状态（2026-12-25）

> 本文件只保留**单一当前状态**；详细阶段历史与实验记录见 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md)。
> 文档中的 `$N150_HOST`、`$N150_USER`、`$LOCAL_REPO`、`$LOCAL_WORK`、`$OLD_BRIDGE`、`$N150_BACKUP` 为占位符；
> 真实内网地址、SSH 命令和本地路径保存在 **git 忽略** 的 `docs/LOCAL_ENV.local.md`（禁止提交）。

- **本 fork**：`feat/opset18` 分支，module 路径仍沿用上游 `github.com/Kazuhito00/onnx-purego-interpreter`；通用 ONNX 运行时与 `tts/melotts`、`stt/sensevoice`、`cmd/wyoming-bridge` 语音适配层在同一仓库，但包边界清晰（上层只依赖公共 `onnx`/`tensor`）。
- **生产状态**：N150 生产端口 10300/7860 当前运行纯 Go **SIMD** 试运行版本（MeloTTS + SenseVoice int8 + Silero VAD 均在进程内）；Python `funasr-openai`/`melo-tts-api` 保留作回滚。生产为试运行，正式质量/稳定性验收仍需继续。当前 SIMD SHA `3b878235…543d`、default `545add65…97d1`；备份 `wyoming-bridge-simd-093b9fb3`、`wyoming-bridge-default-7fd031d4`、`wyoming-bridge.service.before-stage19`。
- **当前性能基线**（生产 2026-12-25 完整 Wyoming 复测，第 19 阶段）：TTS 短句 **0.229s**、v00 **0.751s**、流式 **0.863s**（v00 音频 1.022s，RTF≈0.735）；ASR 2s **0.783s**、13.6s **4.879s**、42s **14.386s**（RTF≈0.34–0.39）；FAILURES 0，峰值 RSS **2.630GB**。TTS 典型长文本已快于实时；ASR 吞吐快于实时。Web UI 已从“固定每 2 秒切段”改为 **Web Audio 采集 PCM + 后端在线 VAD 分段会话（`/api/asr/stream`）**：静音边界优先出段，连续语音最长 4s 安全切段，VAD 漏检有能量覆盖与 finish 整段兜底；13.6s 语音实测可在流中返回中间文本，纯静音返回空。
- **运行时能力**：opset 18 语义、严格 opset/domain 校验、纯 Go SIMD（`GOEXPERIMENT=simd` amd64），以及最热 5x16 卷积内核的 **AVX2+FMA Go 汇编**（`internal/ops/conv1d_tap_amd64.s`，K=3/7/11，默认纯 Go 构建回退）；arm64 NEON 5x16 内核已有单测并在 N150 用 QEMU 验证数值，但未接入运行时 dispatch、未测真机性能。算子覆盖见 [Operators.md](Operators.md)：表内 198 个，纯 Go 支持 165 个（`MatMulInteger` 部分支持），13 个未支持、20 个暂不计划支持。
- **语音模型限制**：MeloTTS（VITS）和 SenseVoice-Small 都不是流式模型；TTS 按句合成；ASR 的“边说边出字”是先在线 VAD 分段再调用非流式 SenseVoice 的伪流式，分段边界可能出现个别字/空格差异；`finish` 对 ≤20s 音频会整段校正，让最终文本对齐离线（13.6s 实测最终 66 字，finish 总耗时约 9.9s；流式中间文本仍在过程中显示）。MeloTTS 同系列没有更大的中文质量型号，SenseVoice 开源发布为 Small；换流式或更高质量模型需要换系列并重新适配。ASR 仍存在已知文本差异（此前五语种样本 3/7 相同、4/7 不同），不能把当前试运行当作正式质量替代。
- **当前开发重点**：统一/脱敏文档、CI 与基准门禁、ASR VAD 流式会话、并发/资源保护已完成首轮；之后再做运行时/服务拆分、算子补全与真机 arm64 性能评估。CI 已加 race、diff-check、arm64 交叉测试编译和相对基准门禁（`scripts/bench-gate.sh`，本机 5x16 K=11 asm/Go≈0.55x）。
- **已知运行边界**：N150 是 x86_64（Intel N150，AVX2/FMA，无 AVX-512），8GB 内存；模型文件约 400MB（MeloTTS fp32 163MB + SenseVoice int8 229MB），`GOMEMLIMIT=3GiB`、`GOMAXPROCS=4`，`MemoryHigh=5G`/`MemoryMax=6G`；不要直接把 42s 整段送 `Recognizer.Transcribe`（内存需求大）。
- **语音包与命令**：`tts/melotts`（MeloTTS 前端 + ONNX 推理）、`stt/sensevoice`（SenseVoice 前端/CTC + fp32/int8）、`stt/vad`（Silero VAD/能量回退）、`cmd/voice-api`、`cmd/wyoming-bridge`（单二进制 Wyoming + Web UI + 可选进程内后端）。模型资产不随仓库分发。

### 功能特性

- **纯 Go**：默认构建为纯 Go 标量实现，可交叉编译；不依赖 cgo。
- **最小依赖**：`google.golang.org/protobuf`；`golang.org/x/text` 用于 MeloTTS 的 NFC 规范化。
- **ONNX 运行时**：opset 18 语义、严格 opset/domain 校验、18 个图优化 pass、SIMD/汇编可选加速、运行期 float32 缓冲池与内存规划。
- **语音服务**：纯 Go MeloTTS/SenseVoice/VAD，支持 Wyoming、Web UI、OpenAI 兼容 `cmd/voice-api`；模型目录不含模型权重。
- **验证**：默认/SIMD/race/交叉编译/arm64 汇编数值测试与算子 ORT 对比测试见 `go test ./...` 及 CI 配置。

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

完整参数、前端规则、API 与已知限制见 [tts/melotts/README.md](tts/melotts/README.md)；历史性能/实验记录见 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md)。

- 纯 Go 文本前端 + ONNX 推理：`New`、`NewFrontend`、`Tokenize`、`Synthesize`、`SynthesizeStream`；默认按句合成。
- 模型目录需要 `model.onnx`（FP32）、`lexicon.txt`、`tokens.txt`、4 个 FST；`model.int8.onnx` 和 `dict/` 当前纯 Go 路径不使用。
- 最热 `conv1dTap5x16F32` 有 AVX2+FMA Go 汇编（仅 `GOEXPERIMENT=simd && amd64`；默认纯 Go 回退），输出与优化前 bit-identical。
- 当前生产 TTS 实测：短句 0.224s、v00 0.761s（音频 1.022s，RTF≈0.745）、流式 0.864s；典型长文本 RTF<1，但仍按句输出，不是句内流式；正式质量验收仍在继续。

### `stt/sensevoice`：SenseVoice 纯 Go STT

完整说明见 [stt/sensevoice/README.md](stt/sensevoice/README.md)；性能/内存见 [stt/sensevoice/PERF.md](stt/sensevoice/PERF.md)；QA 与归因见 [stt/sensevoice/QA.md](stt/sensevoice/QA.md)。

- 纯 Go：16 kHz 单声道 PCM → fbank → LFR/CMVN → ONNX（fp32/int8）→ CTC 贪心解码；支持 `Transcribe` / `TranscribeInt16`。
- 长音频默认经 `stt/vad` + `LongTranscriber` 分段（≤10 s）；短音频单段透传；不要直接把 42s 整段送 `Recognizer.Transcribe`（内存需求大）。
- 已知限制：SenseVoice 非流式；五语种历史样本 3/7 相同、4/7 不同（`en` int8 `gold→code`、`ja/ko/zh_2s` 差异；`开放时间`/`开饭时间` 已确认是 FunASR PyTorch 与 sherpa-onnx 管线差异）；这些差异尚未完成正式质量验收。
- 当前生产 ASR 实测：2s 0.836s / 13.6s 4.968s / 42s 14.417s（RTF≈0.34–0.42）；仍有模型质量和批处理 UI 限制。

## 语音服务接入：`cmd/voice-api` 与 `cmd/wyoming-bridge`

本 fork 新增两种纯 Go 语音服务接入方式（模型权重外置）；**N150 生产端口当前为纯 Go 试运行（Python 两服务保留回滚），正式质量/稳定性验收仍在进行**。

### `cmd/voice-api`：OpenAI 兼容语音 API

完整 flags、请求语义、错误码与 N150 风险见 [cmd/voice-api/README.md](cmd/voice-api/README.md)。

- 单进程 HTTP 服务：`POST /v1/audio/speech`（`audio/wav`）、`POST /v1/audio/speech/stream`（raw PCM s16le + `X-Audio-*` 头）、`POST /v1/audio/transcriptions`（16 kHz mono 16-bit PCM WAV → `{"text":...}`）、`GET /health`。
- 默认懒加载（首次请求才加载模型）；TTS 走 `tts/melotts`、ASR 走 `stt/sensevoice`；长音频默认经 `stt/vad` + `LongTranscriber` 分段（`-vad` 默认 true、`-vad-model` 空=自动发现 `<sensevoice-dir>/vad` 或父目录、`-vad-max-seconds` 默认 10 且校验 2–15）；显式 VAD 路径不存在启动报错，自动发现不到则能量回退；纯 Go 接收后端，不依赖 Python。
- 本机启动示例（模型目录如前述）：

```bash
go run ./cmd/voice-api \
  -listen 127.0.0.1:7890 \
  -melotts-dir $LOCAL_WORK/tts-model \
  -sensevoice-dir $LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -asr-model int8
```

- N150：MeloTTS 目录已有 `/opt/light-tts/models/vits-melo-tts-zh_en`；SenseVoice 已上传并校验到 `/opt/asr-go/models/sensevoice`（`cmd/wyoming-bridge` 默认使用该路径），`cmd/voice-api` 通过 `-sensevoice-dir` 指定。**`cmd/voice-api` 未在 N150 部署/验证；`cmd/wyoming-bridge` 已完成 N150 非生产预览（见下）。**
- 性能/内存限制、只启用单一后端、`GOMEMLIMIT`、bridge 4096 字节流式读取语义等见该目录 README。

### `cmd/wyoming-bridge`：单二进制 Wyoming + Web UI + 进程内后端

详见 [cmd/wyoming-bridge/README.md](cmd/wyoming-bridge/README.md) 与 [deploy/README.md](cmd/wyoming-bridge/deploy/README.md)。

- 单进程提供 Wyoming、Web UI、可选进程内 `-tts-backend=go` / `-asr-backend=go`；默认 HTTP 后端保留回滚兼容。
- 生产参数为 `-listen 0.0.0.0:10300 -ui-listen 0.0.0.0:7860 -tts-backend=go -asr-backend=go -asr-model=int8`；模型目录与部署主机信息用占位符表示，真实值见 git 忽略的本地运维文件。
- Web UI 当前批处理录音/识别；ASR 分段伪流式与并发/资源保护正在实现。
- 生产端口与回滚：Python `funasr-openai`/`melo-tts-api` 保留；当前为试运行，不把试运行当正式质量替代。

## 目标模型 / 硬件特化与调参记录

当前已落地的通用运行时优化与模型适配记录见 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)；历史阶段实验与完整数据见 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md)。本节不再保留已过时的阶段结论。

- 通用运行时按算子/形状/数据类型触发优化，不按模型名分支；`tts/melotts`、`stt/sensevoice`、`stt/vad` 与 `cmd/*` 是显式适配层。
- 当前生产硬件：4 核 Intel N150（AVX2/FMA，无 AVX-512），8GB；生产为纯 Go SIMD 试运行。
- 模型本身均非流式；MeloTTS 同系列没有更高质量中文大模型，SenseVoice 开源发布为 Small。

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

运行时自动应用图优化 pass（当前约 18 个），包括 Conv+BN 融合、LayerNorm/RMSNorm 融合、常量折叠、死节点消除、ConstantOfShape/Exp 常量折叠、同类型 Cast/单输入 Concat 清理（`eliminate_noop_cast`）等。优化保持通用 ONNX 语义，不按模型名/层名分支；各 pass 的验证见 `internal/optimize` 测试与 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md)。

## 内核优化

当前已落地的加速路径：

- **SIMD（可选）**：`GOEXPERIMENT=simd && amd64 && AVX2/FMA` 时启用 float32 GEMM 4×16 微内核、dense stride=1/group=1 conv1d 的 tap 融合内核（5x16/4x16/3x16/2x16/1x16 等，K=1/3/5/7/11 专用/展开、bias 融合）、Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue SIMD，以及 ASR `MatMulInteger` uint8 AVX2 路径；默认构建始终是纯 Go 标量回退。
- **5x16 热块 Go 汇编**：`internal/ops/conv1d_tap_amd64.s` 实现 K=3/7/11 的 AVX2+FMA 内核，`gemm_f32_simd_amd64.go` 分派，原 Go 实现保留为 `conv1dTap5x16F32Go`（`conv1dTap5x16AsmEnabled` 可回退）；只服务最热卷积块，输出与 Go/优化前逐位一致。
- **ARM64 NEON 试验**：`internal/ops/conv1d_tap_arm64.s` 有 K=3/7/11 的 NEON 版本，已用 arm64 单测 + QEMU 验证数值；尚未接入运行时 dispatch，未测真机性能。
- **内存/并行**：运行期 float32 缓冲区池、指令最后使用点槽位释放、conv 输出列块并行、Pad 并行。
- **通用回退**：非 SIMD/非支持形状保持 im2col+GEMM、标量算子或纯 Go 路径；具体触发条件和历史实验数据见 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](docs/MODEL_SPECIALIZATIONS.zh-CN.md) 与 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md)。

## 性能分析

当前性能基线（生产 2026-12-25）：TTS 短句 0.224s / v00 0.761s / 流式 0.864s（v00 RTF≈0.745）；ASR 2s 0.836s / 13.6s 4.968s / 42s 14.417s（RTF≈0.34–0.42）；FAILURES 0，峰值 RSS 2.580GB。历史 ABBA/阶段对比数据见 [docs/CHANGELOG.zh-CN.md](docs/CHANGELOG.zh-CN.md) 与 [tts/melotts/README.md](tts/melotts/README.md)。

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
> 最新验证（2026-12-24 第十二阶段）：默认全量 `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...` 均 exit 0（STT 默认约 26.53s / SIMD 约 9.25s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；`stt/sensevoice/QA.md` 与 N150 五语种回归记录（`n150-asr-regression.md`，未入库；回归基于更早 `511a91c9…`）记录 QA/参照。`tts/melotts` 前端测试需设置 `MELOTTS_MODEL_DIR`，未设置时 Skip；TTS 模型 smoke test 默认 Skip，需 `MELOTTS_E2E=1`；完整 TTS/STT 模型推理测试耗时且占用较多内存，机器内存紧张时请使用轻量测试命令、不要并发运行大模型测试。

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
