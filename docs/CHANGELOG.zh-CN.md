# 本 fork 变更记录（CHANGELOG）

本文件记录 [github.com/myml/onnx-purego-interpreter](https://github.com/myml/onnx-purego-interpreter)（分支 `feat/opset18`）相对上游 [Kazuhito00/onnx-purego-interpreter](https://github.com/Kazuhito00/onnx-purego-interpreter) 的文档与能力变更。

> 说明：路线图中尚未完成的项目（N150 部署与实测、TTS/STT 性能优化、VAD/分段服务化、完整单二进制（ffmpeg/非 WAV 上传等）、SIMD P1/完整接线、opset 18 P1 剩余项）不在此列为已交付；当前状态以 [README.md](../README.md) 的“当前进展”为准。本文档不替代发布说明，功能可用性以对应代码与测试为准。

## 2026-12-24（第二阶段收尾：conv1d 优化、opset 18 P1、语音服务接入原型）

### conv1d 性能优化

- `internal/ops/conv.go` 的 3-D `conv1d` float32 路径改为 im2col + 现有 GEMM（支持 stride / dilation / 正负 pad / group / bias；K=1 特化、scratch 复用、按输出通道并行）。
- 默认构建即比原标量四重循环快约 9x；`GOEXPERIMENT=simd` 再约 2x。
- MeloTTS 实测：v00 `你好世界。` 优化前 47.4s → 默认 5.29s → SIMD 2.44s；`。` 11.7s → 1.50s → 0.70s；`a。` 13.8s → 1.61s → 0.79s。
- 零噪声与 ORT 的 maxAbs：v00 默认 8.77e-6 / SIMD 1.09e-5；短文本约 1e-7。
- 剩余热点：`ConvTranspose` 1-D、depthwise、elementwise/activation、norm/attention；**N150 未实测**，TTS 仍非实时（v00 RTF 约 5.2 默认 / 2.4 SIMD）。

### opset 18 P1 五项

- `Pad` 18 `axes`（第 4 输入；旧版本忽略；负 padding 仍支持）。
- 10 个 Reduce 的 `noop_with_empty_axes` + axes 来源优先级。
- `Reshape` 的 `allowzero`。
- `Split` 18 的 `num_outputs`。
- `LayerNormalization` 多输出 `Mean` / `InvStdDev`；`stash_type != 1` 明确报错。
- `analysis` 中对应 warning 已移除；仍有 Resize 18 的 `axes` / `antialias` 等剩余 warning。
- 测试：`internal/ops/opset18_semantics_test.go`、`internal/analysis/reshape_allowzero_test.go`。
- 剩余 P1：Resize 18 高级属性、Cast 全矩阵、LayerNorm f16/f64、Split `split` 输入边界、版本化注册/矩阵等。

### 语音服务接入原型

- 新增 `cmd/voice-api`：纯 Go OpenAI 兼容语音 API（`/v1/audio/speech` WAV、`/v1/audio/speech/stream` raw PCM s16le + `X-Audio-*` 头、`/v1/audio/transcriptions` 16k mono 16-bit WAV、`/health`）；默认懒加载；纯 Go 接收后端，不依赖 Python；性能/内存限制与 N150 风险见 `cmd/voice-api/README.md`。
- 新增 `cmd/wyoming-bridge`：把现有 Web/Wyoming bridge 以新目录纳入 fork（embed `web/index.html`）；默认 `-tts-backend=http -asr-backend=http` 保持现网行为；`-tts-backend=go -asr-backend=go` 可进程内调用 `tts/melotts` / `stt/sensevoice`；`go build ./cmd/wyoming-bridge` 得到单二进制（Web UI + Wyoming + 进程内模型；非 WAV 上传在 UI 中仍走 ffmpeg；模型权重外置）。详见 `cmd/wyoming-bridge/README.md`。
- 本机开发副本实测（非 N150）：纯 Go TTS `。` 整段 2.31s / 流式 2.19s、约 880MB；ASR int8 2s `开饭时间` 2.88s、约 1082MB。
- **尚未部署 N150**；`cmd/wyoming-bridge` 默认仍为 HTTP 后端，未改动现有 `/root/n150/wyoming-bridge` 与 N150 环境；当前不替代线上 TTS/STT 服务。完整单二进制仍需解决 ffmpeg/非 WAV 上传与性能、VAD/部署。

### 验证

- `MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...`：全绿（含 `cmd/voice-api`、`cmd/wyoming-bridge` 回归测试、`stt/sensevoice` 约 40s）。
- `go vet ./...`、`go build ./...`：通过。
- `GOEXPERIMENT=simd go test ./internal/ops ./onnx ./tts/melotts`：通过。
- `git diff --check`：干净。

### 文档

- `README.md`：更新当前进展、SIMD/conv1d 状态、TTS 端到端验证表与性能数字、opset 18 P1、语音服务接入章节（启动示例，本机与 N150 路径）、测试命令；继续明确尚未部署/未替代线上。
- `Operators.md`：更新 Pad、Reduce、Reshape、Split、LayerNormalization、Resize 备注；统计数字不变。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

## 2026-12-24（补充：Pad 负 padding 修复、TTS 端到端验证）

### 修复：Pad 负 padding（裁剪）

- `internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 之前对负 pads 会因切片下溢 panic（MeloTTS 极短文本 `。`（L=3）、`a。`（L=5）会触发）。现改为逐维拆分正 padding / 负裁剪 + 坐标映射，并支持裁剪 + padding 组合。
- 新增 `internal/ops/pad_negative_test.go`（1-D / 2-D 裁剪、裁剪 + padding 回归）。

### TTS 端到端补充

- `。`：11264 样本，纯 Go 11.7s，与 ORT maxAbs=7.11e-8。
- `a。`：13312 样本，13.8s，maxAbs=1.47e-7。
- v00 `你好世界。`：45056 样本，47.3s，maxAbs=5.65e-6（meanAbs 9.2e-8）。
- 新增门控 `TestSynthesizeShortTextSmoke`（`MELOTTS_E2E=1`，约 12s，默认 Skip）；`tts/melotts/README.md` 已更新。
- 上述 TTS 端到端数值对照为外部验证（不是默认仓库自动测试）；本机 4 vCPU 耗时/RTF 很高，当前不能替代线上服务。

### 验证

- `MELOTTS_MODEL_DIR=/root/n150/work/tts-model go test -count=1 ./...`：全绿。
- `go vet ./...`：通过。
- `GOEXPERIMENT=simd go test ./internal/ops ./onnx ./tts/melotts`：通过。
- `git diff --check`：干净。

### 文档

- `README.md`：补充 Pad 负 padding 修复、TTS 极短文本/端到端验证表与最新测试命令。
- `Operators.md`：更新 `Pad` 备注（负 pads 裁剪、裁剪 + padding 与回归单测）。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

## 2026-12-24（更新：严格 opset 校验、SIMD P0、纯 Go TTS/STT 包）

### 严格 opset / domain 校验

- Session 加载期接入严格校验：`onnx/engine.go` 调用 `analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())`；不支持的算子/域、缺失或冲突的 opset、明显的版本语义矛盾作为加载期错误，未覆盖的 opset 18 语义保留为 `Warnings()` 警告。
- 子图 opset 继承、`ai.onnx` 域归一、`com.microsoft` 域的 `Attention` / `RotaryEmbedding` 已支持；默认不限制最大 opset（**不拒绝 >18 的模型**）；MeloTTS 加载 warnings=0。
- 实现与测试见 `internal/analysis/opset.go` 及其测试（`internal/analysis/opset*_test.go` 等）以及 domain 相关测试。

### SIMD P0

- 落地文件：`internal/ops/gemm_f32_simd_amd64.go`、`internal/ops/gemm_packed_simd_amd64.go` 等（对应 fallback 与 CPU 能力判断文件）；接入 `KernelConfig.UseSIMD`。
- 启用条件：`GOEXPERIMENT=simd` 构建 + amd64 + CPU 支持 AVX2/FMA；默认构建仍为纯 Go 标量实现。
- 现状：GEMM 微内核在本机约 10x；仍只覆盖 P0 GEMM 路径，通用 tiled / `FusedMatMul` 等未完全接线，N150 未实测。状态为 **P0 已落地，P1 / 完整接线待做**，不视为全部完成。

### 纯 Go TTS 运行时（`tts/melotts`）

- 新增 MeloTTS 文本前端 + ONNX 推理 + 后处理 + 句级流式；默认与 N150 当前 MeloTTS / sherpa-onnx 配置对齐：规则顺序 `date, number, phone, new_heteronym`，`noise_scale=0.667` / `noise_scale_w=0.8`，`length_scale=1.0`，`silence_scale=0.2`，`sid=1`。
- API：`melotts.New`、`NewFrontend`、`Tokenize`、`Synthesize`、`SynthesizeStream`；完整说明见 `tts/melotts/README.md`。
- 验证：20 条单句 x/tones 与 sherpa 逐元素一致；8 条多句前端一致；14 条文本 × 7 规则组合 FST 与 kaldifst 逐字节一致（98/98）；300 条随机 FST 语料 300/300；零噪声 `你好世界。` 纯 Go 输出 45056 样本，与 ORT 参考 maxAbs=5.65e-6、meanAbs=9.2e-8（外部验证）。
- 性能风险：本机 4 vCPU 合成耗时约 47s（RTF 很高），N150 未实测；不能宣称实时代替现网。

### 纯 Go STT 运行时（`stt/sensevoice`）

- 新增 fbank / LFR / CMVN / CTC 纯 Go 前端与解码 + ONNX 推理（fp32 / int8）；默认 `Language=auto`、`ITN=false`（与现网 FunASR 对齐）。
- API：`sensevoice.New`、`Transcribe`、`TranscribeInt16` 等；说明见 `stt/sensevoice/README.md`，性能与内存见 `stt/sensevoice/PERF.md`。
- 验证：已用 2 s / 5.6 s 等向量与 ORT 对照；长音频 42 s 峰值约 9.7 GB（int8 约 9.8 GB），N150（8 GB）必须 VAD 切段 ≤10–15 s。
- 风险：int8 可能有精度差异（如英文 `gold` → `code`），默认 `Model=auto` 优先 fp32；包内不含 VAD、重采样与 HTTP 服务；N150 未实测。

### 测试与验证

- 本次更新时：`go test ./...` 全绿（含 `stt/sensevoice` 约 38s；`tts/melotts` 前端测试在设置 `MELOTTS_MODEL_DIR` 时运行，默认 Skip）；`go vet ./...` 通过。
- `tts/melotts` 默认仅运行前端测试；端到端模型验证为外部验证。`stt/sensevoice` 模型/音频缺失时相关测试自动 Skip，`TestPerfMetrics` 需 `SENSEVOICE_PERF=1`。

### 文档

- `README.md`：更新“本 fork 说明”“当前进展”“功能特性”“安装/依赖（新增 `golang.org/x/text`）”“内核优化（SIMD P0 状态）”“开发/测试命令”；新增“纯 Go TTS / STT 包”章节与最小 API 示例（TTS、STT）；补充性能风险、N150 约束与 Go 1.26+ 要求。
- `Operators.md`：补充 opset/domain 校验说明与 `Attention` / `RotaryEmbedding` 的 `com.microsoft` 域/别名说明；算子统计不变（198 中 165 已支持，13 未支持，20 暂不计划支持）。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

### 路线图状态（摘要）

- 已落地：核心运行时、opset 18 目标模型支持、严格 opset/domain 校验、SIMD P0、`tts/melotts` 与 `stt/sensevoice` 包。
- 尚未完成：接入现有 Web / Wyoming 单二进制与生产部署、TTS/STT 性能优化、N150 实测与 VAD/分段服务化、SIMD P1/完整接线。
- 当前尚未替代线上 TTS/STT 服务；N150 上构建/运行需要 Go 1.26+。

## 2026-12-24（feat/opset18 工作区）

### 算子与运行时

- **新增随机算子（6 个）**：`RandomNormal`、`RandomNormalLike`、`RandomUniform`、`RandomUniformLike`、`Bernoulli`、`Multinomial`。
  - 实现：`internal/ops/random.go`，注册于 `internal/ops/opset.go` 的 `RegisterAll`。
  - 支持情况：浮点输出类型 f32/f64；`Bernoulli` 另支持 i32/i64/u8/bool 输出；`Multinomial` 支持 i32/i64 输出。详见 `Operators.md`。
  - 单测：`internal/ops/random_test.go`。
- **会话级随机可复现**：新增 `onnx.WithRandomSeed(seed uint64)`。
  - 同一 `Session` 多次 `Run`（含 `RunDebug`）可复现；未设置 seed 时每次 `Run` 变化；节点自带 `seed` 属性优先；同一运行中的多个无 seed 节点使用不同派生种子。
  - 实现：`onnx/random_seed.go`、`onnx/options.go`、`onnx/engine.go`；单测 `onnx/random_seed_test.go`、`onnx/random_session_test.go`；回归模型生成器 `gen_random_session`（`testdata/generate_test_models.py`）。
- **`MatMulInteger`（部分支持）**：新增用于 SenseVoice INT8 模型的整数矩阵乘，支持 `A` 为 rank ≥ 2 的 N-D、`B` 为 2-D、`A`/`B` 同为 uint8 或 int8、标量零点、int32 输出；**N-D `B` 广播与逐通道零点尚未完整支持**（非标量零点会报错）。
  - 实现：`internal/ops/matmul_integer.go`；单测 `internal/ops/matmul_integer_test.go`；暂无 Python ORT 对比用例。
- **`ConvTranspose` 支持 1-D**：新增 3-D 输入/权重的 1-D 转置卷积（支持 `strides`、`pads`、`dilations`、`group`、`output_padding`、`bias` 及可选 `output_shape`），用于 MeloTTS / VITS 波形上采样；既有 2-D 支持保留。
  - 实现：`internal/ops/conv.go`；单测 `internal/ops/conv_transpose_1d_test.go`。
- **`Cast` 类型补齐**：补齐 bool（运行时以 uint8 表示）/uint8 源到 INT32、INT64、DOUBLE 的转换，以及 INT32、DOUBLE 源到 BOOL 的转换；目标类型支持 FLOAT / DOUBLE / INT8 / INT32 / INT64 / BOOL。已知缺口：INT8 目标尚不支持 float64 源，目标 UINT8 等类型尚未支持。
  - 实现：`internal/ops/unary.go`；单测 `internal/ops/cast_bool_test.go`。
- **初始化（materialize）**：支持 `uint8` / `int8` 标量数据存于 `int32_data`（量化模型 `zero_point` 常见形式）。
  - 实现：`internal/materialize/materialize.go`；单测 `internal/materialize/uint8_scalar_test.go`。
- **开发中/计划中**：opset/domain 严格化与 SIMD 接入正在开发中；SIMD 目前仅作为 `GOEXPERIMENT=simd` 构建下的实验性开关存在（`KernelConfig.UseSIMD`），默认构建仍走纯 Go 标量内核。纯 Go TTS/ASR 前端（lexicon / FST / fbank）正在开发中。以上均未在本文档中视为已完成。

### 验证状态

- MeloTTS ONNX 图（opset 18）可在本仓库以纯 Go 跑通；零噪声条件下与 ONNX Runtime 数值一致（最大误差约 1e-9 量级）。该数值对比为**外部验证**，不是仓库自动测试。
- SenseVoice（STT 目标）模型 fp32 与 int8 均可在本仓库以纯 Go 跑通；`MatMulInteger` 为部分支持（见上）。
- 上述“可跑通”与外部验证结果来自开发过程中的验证；仓库内自动测试覆盖情况见下文“测试与数据生成”。

### 测试与数据生成

- 新增单测：`internal/ops/random_test.go`、`internal/ops/matmul_integer_test.go`、`internal/ops/conv_transpose_1d_test.go`、`internal/ops/cast_bool_test.go`、`internal/materialize/uint8_scalar_test.go`、`onnx/random_seed_test.go`、`onnx/random_session_test.go`。
- `testdata/generate_test_models.py` 新增 `gen_random_session`；生成目录 `testdata/random/` 已加入 `.gitignore`。该用例不参与 ORT 数值对比，仅用于 Go 会话随机性测试。
- 6 个随机算子与 `MatMulInteger` 暂无 Python ORT 对比测试，`Operators.md` 中其 `Test` 列留空；随机算子的 Go 单测校验形状、dtype、分布统计与 seed 可复现性。

### 文档

- `README.md`：中文主文档；新增“本 fork 说明”“当前进展”“新增 API：WithRandomSeed”“新增算子与行为变更”“测试与数据生成（含 random 模型）”等章节，并按 `Operators.md` 重新统计算子覆盖。
- `README_JA.md`：由原日文 `README.md` 通过 `git mv` 保留，仅更新语言导航。
- `README_EN.md`：保留英文内容，仅更新语言导航。
- `Operators.md`：翻译为中文版；本次更新将 6 个随机算子与 `MatMulInteger` 标记为已支持并重新统计（198 个算子中 165 个已支持，13 个未支持，20 个暂不计划支持），补充 `ConvTranspose` 1-D 与 `Cast` 类型说明。
- `docs/CHANGELOG.zh-CN.md`：新增本变更记录。

### 路线图状态（摘要）

- 已打通：opset 18 目标模型（MeloTTS、SenseVoice fp32/int8）支持。
- 开发中：opset/domain 严格化、SIMD 接入、纯 Go TTS/ASR 前端（lexicon / FST / fbank）。
- 计划中：纯 Go 运行 MeloTTS TTS 与 SenseVoice STT 并接入 Web / Wyoming。
