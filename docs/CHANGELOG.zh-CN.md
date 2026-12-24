# 本 fork 变更记录（CHANGELOG）

本文件记录 [github.com/myml/onnx-purego-interpreter](https://github.com/myml/onnx-purego-interpreter)（分支 `feat/opset18`）相对上游 [Kazuhito00/onnx-purego-interpreter](https://github.com/Kazuhito00/onnx-purego-interpreter) 的文档与能力变更。

> 说明：路线图中尚未完成的项目（N150 生产切换/回滚演练、最新默认二进制 `f024f404…` N150 实测、最新二进制 `4eee82f6…` 并发/混合/语料/变体复测、完整单二进制非 WAV 上传、TTS 性能（B 方案已落地：本机 v00 完整 417.6ms；第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚，无新代码/新二进制，B 方案已到上限、安全小优化预期 <1–2%；N150 最新仍 `4eee82f6…`，v00 1.317s、仍约 1.3x 实时，不要写已实时；不做 INT8/量化/汇编）、剩余非 same-shape binary（2.6ms/0.6% 未改）/共享 bias 广播（已做，剩余 A 广播受寄存器限制）、长音频分段生产化（fp32 长音频分段评估等）、SIMD P1/完整接线、opset 18 P1 剩余项）不在此列为已交付；当前状态以 [README.md](../README.md) 的“当前进展”为准。本文档不替代发布说明，功能可用性以对应代码与测试为准。目标模型/硬件特化与调参登记见 [docs/MODEL_SPECIALIZATIONS.zh-CN.md](MODEL_SPECIALIZATIONS.zh-CN.md)；MeloTTS 模型图/量化可行性分析见 [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](TTS_GRAPH_ANALYSIS.zh-CN.md)。当前与现网 Python/sherpa 同模型对比均更快；`开放时间` vs `开饭时间` 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug（[QA.md](../stt/sensevoice/QA.md)）；**N150 五语种回归（更早 `511a91c9…`）3/7 相同、4/7 不同，ASR 当前建议 no-go 切生产**（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚）；TTS no-go；不整体切双 go；未切生产、未做生产切换/回滚演练。

## 2026-12-25（第十九阶段：流式 ASR finish 短/中音频整段校正）

- 流式分段会因边界丢/多字（13.6s 实测 67 vs 离线 66）；`asrStreamSession.finish` 对 ≤20s 且 RMS≥0.001 的音频整段重识别一次，最终文本对齐离线；>20s 保留流式分段结果，避免停止后长时间等待；整段校正失败时保留已有流式文本。
- 验证：默认+SIMD 全量测试通过；生产部署 SIMD `3b878235…543d` / default `545add65…97d1`；流式实测：静音返回空；2s → `开饭时间`（4 字）；13.6s 流中 first_text≈1.30s，finish 总耗时≈9.90s，最终 66 字与离线一致；页面无硬编码 IP。生产完整 Wyoming 复测见部署记录。
- 备份：`wyoming-bridge-simd-093b9fb3`、`wyoming-bridge-default-7fd031d4`、`wyoming-bridge.service.before-stage19`。


## 2026-12-25（第十八阶段：文档脱敏/统一、CI 基准门禁、ASR VAD 流式会话与资源保护）

- **文档/隐私**：新增 git 忽略的 `docs/LOCAL_ENV.local.md` 保存真实内网 IP、SSH 命令、本地路径、生产 SHA/备份；测试/示例代码中的本地模型路径硬编码改为环境变量或占位符；仓库文档统一占位符 `$N150_HOST`/`$N150_USER`/`$LOCAL_REPO` 等；Web UI 页脚改为 `window.location.hostname` 动态显示，移除硬编码 IP。清理 README/部署/包 README 中过时的“未切生产/不写汇编/未实时/no-go”等阶段结论，统一指向当前状态与 CHANGELOG（历史细节保留在 CHANGELOG 和部署历史章节）。
- **CI/门禁**：`.github/workflows/ci.yml` 加入 `feat/opset18` 触发、默认构建 race（tensor/onnx/cmd bridge）、`git diff --check`、linux/arm64 测试交叉编译、`benchmark-gate` job；新增 `scripts/bench-gate.sh` 与 K=11 5x16 Go/asm 基准（无 AVX2/FMA 自动 skip）。本机 asm 中位 733.7ns vs Go 1328ns（约为 Go 的 0.552x）通过。
- **ASR 流式会话**：新增 `stt/vad.Stream` 在线 Silero VAD（持久 LSTM state/context、静音/最大段长分段、Flush、VAD 失败/漏检能量覆盖）；`cmd/wyoming-bridge` 新增 `/api/asr/stream` 创建、`/{id}/chunk` raw PCM16LE、`/{id}/finish`、DELETE 取消；Web UI 改为 Web Audio PCM 采集/重采样 + 0.5s 块上传 + 累计文本，**移除前端固定每 2 秒切分**。
- **兜底与资源保护**：流式 UI 静音阈值 0.6s、连续语音 max 4s；VAD 判静音但 RMS≥max(0.005,4×EnergyAbsFloor) 连续 4 帧能量覆盖；`finish` 无任何文本但整段 RMS≥0.001 时整段兜底，纯静音不触发；单会话 ≤60s、活跃会话 ≤8、空闲 2min 过期；UI ASR/TTS 非阻塞并发槽位，忙时 429+Retry-After；`/api/asr` 上传 25MB/最长 60s；HTTP Server 加 ReadTimeout 120s/MaxHeaderBytes/客户端取消传递。旧 `/api/asr`、`/api/tts`、`/api/settings` 与 Wyoming/voice-api 协议/端点保持兼容（新增 429 与 60s 上限）。
- **验证**：默认+SIMD 全量 `go test ./...`、race（tensor/onnx/cmd/wyoming-bridge）、vet/build/`git diff --check`、arm64 测试交叉编译、JS 语法检查、benchmark gate 全部通过。N150 生产部署新 SIMD `093b9fb3…4080`、default `7fd031d4…c436`，完整 Wyoming 复测 FAILURES 0：TTS `。` 0.211s / v00 0.760s（RTF≈0.744）/ 流式 0.896s；ASR 0.834/4.991/14.361s；峰值 RSS 2.673GB。流式接口实测：静音返回空；13.6s 语音流中返回中间文本、finish 5.323s（流式分段文本 67 字 vs 离线 66 字，边界差异已知）；页面无硬编码内网 IP。备份 `wyoming-bridge-simd-fa18ca79`、`wyoming-bridge-default-69bd47bd`、`wyoming-bridge.service.before-stage18`。


## 2026-12-25（arm64 NEON 5x16 试验：仅 QEMU 数值验证，未接入运行时）

- N150 是 x86_64，不能原生运行 arm64；在 N150 安装 `qemu-user`（QEMU 10.0.13），确认 `qemu-aarch64 -cpu max` 可运行 Go arm64 二进制。
- 新增 `internal/ops/conv1d_tap_arm64.s`（`conv1dTap5x16F32AsmARM64`，K=3/7/11、dilation、bias，5 行×16 列 NEON；V0-V19 累加、V20-V23 B、V24 广播 A、V25 常量 1.0）与 `conv1d_tap_arm64.go` 声明、`conv1d_tap_asm_arm64_test.go` 测试；**目前只用于 arm64 单元测试，运行时 arm64 仍走纯 Go 回退，未接入 dispatch**。
- 修正点：arm64 Go 汇编的 `VADD` 是整数向量加，浮点 bias 用 `VADD` 会把 float 位当整数加（探针 `-5 + -2 = -1.469e-38`）；改用 `VFMLA V24.S4, V25.S4, Vacc.S4`（V25=1.0）后数值正确。
- 验证：CT103 用 Go 1.26 交叉编译 arm64 测试二进制，上传 N150 后用 `qemu-aarch64 -cpu max` 运行 `TestConv1dTap5x16AsmMatchesRefARM64`，整数用例逐位一致、随机用例容差通过，PASS。QEMU 仅验证正确性，**不能测 arm64 性能**；真实性能仍需 arm64 机器/VM。amd64 默认/SIMD 单测回归通过。


## 2026-12-25（第十七阶段：5x16 热块 AVX2+FMA Go 汇编）

- 用户明确放开“最热块用 Go 汇编试用”；仅 `GOEXPERIMENT=simd && amd64` 启用，默认构建仍纯 Go。
- 新增 `internal/ops/conv1d_tap_amd64.s`：`conv1dTap5x16F32Asm` 实现 K=3/7/11、dilation、bias 的 5 行×16 列 AVX2+FMA 内核；`gemm_f32_simd_amd64.go` 入口分派，原 Go 实现保留为 `conv1dTap5x16F32Go`（`conv1dTap5x16AsmEnabled` 可切换）；其它 K/默认构建走 Go。汇编使用 10 个 YMM 累加器、5 权重行指针、2 个 B 向量 + 1 个广播 A；FMA/bias/写回顺序与 Go 一致。Go asm 探针确认 `VFMADD231PS a,b,dst` 为 `dst += a*b`。
- 验证：新增 `internal/ops/conv1d_tap_asm_amd64_test.go`，asm vs Go 在 K=3/7/11、dilation=1/2、bias 有/无、不同 i/j 全部逐位一致；TTS e2e bit-identical、ORT maxAbs 3.69921e-6；默认+SIMD 全量测试、vet/build/diff、race 通过。
- 性能：本机 v00 ABBA 中位 356.5→263.0ms（约 −26%）；N150 harness v00 0.737–0.777s（上一版 1.198–1.226s，约 −38%）、短句 0.209–0.211s（上一版 0.300–0.303s）、三句 16.05s/1445MB（上一版 23.09s/1408MB）。
- 生产复测：TTS 0.224/0.761/0.864s（v00 RTF≈0.745，首次快于实时）；ASR 0.836/4.968/14.417s（未受影响）；FAILURES 0；峰值 RSS 2.580GB；页面 200、三服务 active。
- 部署：新 SIMD `fa18ca79…67bd`、default `69bd47bd…d248`；备份 `wyoming-bridge-simd-e1a28aba`/`wyoming-bridge.service.before-stage17`；GOMEMLIMIT/GOMAXPROCS 保留，Python 保留回滚。仅最热 5x16 试验，未做其他算子/ASR 汇编；正式质量/稳定性评估与 ASR no-go 维持。


## 2026-12-25（第十六阶段：运行期 float32 缓冲区池）

- 新增 `tensor/pool.go`：按容量 2 的幂分级的 `sync.Pool`，`GetFloat32`（清零）/`GetFloat32Uninitialized`，单缓冲区上限 32MiB；`Dense` 增加 `poolable` 所有权、`NewDenseFloat32Pooled`、`MarkNonPoolable`、`ReleaseBuffer`、`SharesBuffer`（含偏移 view 的重叠判断）。
- `onnx/run_compiled.go`：初始化权重/输入/子图捕获/图输出不可池化；每条指令检测输入-输出、输出-输出缓冲重叠；`ReleaseSlots` 最后使用点归还池化中间缓冲区。此前 ReleaseSlots 只清引用，现在真正复用。
- 算子接入：`conv1d` 输出用零初始化池缓冲（VAD OC=1/outL=1 回归要求）；`binary_fast`、float32 activation（Relu/LeakyRelu/Sigmoid/HardSigmoid/HardSwish/Tanh/Elu/Swish/Softmax/PRelu 等）用池化输出；`Pad` 零初始化池缓冲；Slice 暂不池化。
- 正确性：初版池化导致 `stt/vad` 静音误判（VAD If 子图 Conv 小形状依赖零初始化），Conv 改零初始化池缓冲后修复；`stt/vad`、默认+SIMD 全量测试、`go test -race ./tensor ./onnx` 通过；音频 bit-identical、ORT maxAbs 3.69921e-6。
- 性能：本机 v00 ABBA 中位 361.7ms→336.5ms（约 −7%）；N150 harness v00 1.198–1.226s（上一版 1.221–1.229s）、短句 0.300–0.303s（上一版 0.311s）、三句 23.09s/maxrss 1408MB（上一版 23.69s/1465MB）。池保留缓冲使生产峰值 RSS 2.533→2.590GB（略高，仍远低于原 5.88GB）。
- 生产：新 SIMD `e1a28aba…071a`、default `926ea60b…41ed` 已部署；TTS 0.305/1.250/1.382s、ASR 0.851/4.978/14.343s、FAILURES 0；备份 `wyoming-bridge-simd-8a92b7f9`/`wyoming-bridge.service.before-stage16`；`GOMEMLIMIT=3GiB`/`GOMAXPROCS=4` 保留；Python 服务保留回滚。TTS no-go、ASR 当前 no-go 正式结论维持。


## 2026-12-24（第十五阶段：内存规划释放槽位、列块细粒度并行、生产端口切纯 Go 试运行）

- **内存规划（第 1 项）**：`internal/lowering/plan.go` 增 `Instruction.ReleaseSlots`/`computeReleaseSlots`（图输出、初始化权重、子图捕获保护）；`onnx/run_compiled.go` 指令执行完后清空最后使用的输入槽位；新增 `internal/lowering/release_test.go`。本地三句探针峰值 3.15GB→1.63GB、存活堆 1.78GB→0.64GB；N150 单跑三句 maxrss 3012MB→1465MB（−51%）；生产完整测试峰值 RSS 5.88GB→2.533GB；音频 bit-identical、maxAbs 不变。耗时基本不变。
- **细粒度并行（第 2 项）**：`internal/ops/gemm_f32_simd_amd64.go` 的 `conv1dF32FusedTapGemm` 直接输出路径按输出列切 2–4 块（按组数/worker 选择），保留 5x16 内核；本机 v00 ABBA 中位 384.9ms→356.8ms（约 −7%）；N150 harness v00 1.221–1.229s、短句 0.311s；bit-identical。持久线程池无收益，未引入。
- **生产端口切纯 Go（用户要求试运行）**：`wyoming-bridge.service` 改用 `/opt/light-tts/wyoming-bridge-purego/wyoming-bridge-simd`，`-tts-backend=go -asr-backend=go -asr-model=int8`，端口 10300/7860；Python 两服务保留、备份 `$N150_BACKUP/`；最新 SIMD `8a92b7f9…7276e2`、default `cf64cc74…3c736`。覆盖运行中二进制需上传 `.new` 后原子 mv（直接覆盖会 ETXTBSY）。
- **OOM 事件**：15:01:14 bridge 被 OOM 杀（峰值 6.4GB、CPU 3min9s、systemd 重启）。根因：三个短句合计 17.25s 音频/23.4s N150 本身重 + 之前 42s ASR/多轮 TTS 验证高水位 5.88GB + unit 无内存上限。加 `GOMEMLIMIT=3GiB`、`GOMAXPROCS=4`；探针证明无泄漏；内存规划后单跑三句 maxrss 1465MB。
- **生产验证**：TTS 0.316/1.279/1.389s（v00 RTF≈1.25，不写已实时）；ASR 0.781/4.939/14.475s；文本全匹配、FAILURES 0、峰值 RSS 2.533GB；三服务 active、页面正常。TTS no-go、ASR 当前 no-go 的正式结论维持；当前为试运行，未回滚 Python。
- **测试**：默认+SIMD 全量 exit 0（STT 25.50s/9.62s）；`go vet`/`go build`/`git diff --check` 通过。


## 2026-12-24（第十四阶段：移除默认未启用 Profiler 的逐节点 MemStats 开销）

- **问题（N150 profile 实测）**：`NewSessionWithOptions` 总是把未启用的 `Profiler` 注册到观察者列表，`runCompiled` 固定 `observe=true`，导致每个节点两次 `getAllocBytes()` → `runtime.ReadMemStats`；N150 3 次 TTS 合计约 0.25s CPU、占 profile 1.87%，约 6% 单次时间；实际推理未启用任何 profiler。
- **修复**：`onnx/observer.go` 新增可选接口 `AllocStatsObserver`（`WantsAllocStats() bool`）、`observerList.hasActiveObservers()`/`wantsAllocStats()`；`onnx/profiler.go` 的 `Profiler.WantsAllocStats()` 仅在启用时返回 true；`onnx/run_compiled.go` 与 `onnx/engine.go` 只有活跃观察者才逐节点回调，只有需要分配统计时才读取 MemStats。默认未启用 Profiler 不触发；启用 Profiler 仍记录 `AllocBytes`；未知观察者保持原行为，可用 `AllocStatsObserver` 显式关闭。新增 `onnx/observer_test.go`。
- **验证**：默认+SIMD 全量测试 exit 0（STT 26.38s / 10.00s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；`tts-e2e` v00 419.0ms、harness 390–420ms、短句 120.9–128.8ms；与优化前 Go 输出 **bit-identical**、ORT maxAbs 仍 3.69921e-6。N150 新 profile 中 `getAllocBytes/ReadMemStats` 为 0。
- **N150 第十四阶段预览（新二进制，已停止，未切生产）**：SIMD `30f8f82c…a00353`、default `b31ce4b6…ff54d`；TTS `。` 0.317s、v00 1.257s（RTF≈1.23，仍约 1.2x 实时）、流式 1.379s；ASR 0.825/5.550/18.266s；文本全匹配、FAILURES 0、峰值 RSS 3.361GB；上一版 `4eee82f6…`：TTS 0.424/1.317/1.446s、ASR 0.903/5.823/19.298s。预览停止、生产 10300/7860/三服务/settings 未变；TTS no-go、ASR 当前 no-go 切生产维持。
- **修正**：此前“B 方案已到上限”为第十三阶段结论；本轮在 N150 profile 发现观察者热路径开销并落地，B 仍有挖掘空间，后续以新 profile 为准。
- **未保留候选**：LeakyRelu copy 并行、同形 binary 并行阈值 64Ki→16Ki；本机 ABBA 波动大、无明确收益，已回滚；N150 未测。新 N150 profile 剩余候选：`simdBinarySameShapeF32` 约 3%、`opLeakyRelu` 约 1.1%、memclr/分配/GC 约 3–4%、主线程串行约 0.21s/次；继续属小收益。


## 2026-12-24（第十三阶段收尾：B 扩展失败实验已回滚；无新代码/新二进制；B 方案到上限）

### B 扩展实测（未保留；已全部回滚；无新代码/新二进制；HEAD `a57ed14`）

用户选 B 后，本轮两项 B 扩展实测均未达保留阈值、已全部回滚；当前 HEAD `a57ed14`（写文档前工作树干净；本轮仅文档变更），**没有新代码/新二进制**，**最新 N150 仍是 SIMD `4eee82f6…5defed`**（TTS v00 1.317s、RTF≈1.29、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s；未切生产）。

- **可复用 worker 池（临时实现，已回滚）**：当前 TTS v00 profile wall **428.96ms**、CPU **1.02s**、平均约 **2.38 核**（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78% flat/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 相关约 3–5%。池化 ABBA：v00 6 次 baseline **405.49/405.74/380.75/380.77/386.58/383.20，中位 384.9ms**；池化 **394.48/411.31/362.23/400.39/389.89/373.76，中位 392.2ms（慢约 1.9%，未达 ≥3%）**；短句中位 142.2→136.1ms 但含 201.9ms 离群；完整日志 v00 **403.16→419.31ms 未更快**。结论：goroutine 创建不是主要成本，channel 唤醒/WaitGroup/原子调度抵消收益，**不采用**。
- **K=11/7 完全展开（未改代码）**：当前 5x16 通用分支已是 5-tap→3-tap→1-tap 展开（K=5→5、K=7→5+2、K=11→5+5+1；K=3 专用全展开）；微基准 K=11 当前 3916–3974ns vs 全展开 3871–3920ns（0.5–1.5%），K=7 2623–2631 vs 2556–2572ns（2.5%）；按 FLOPs 加权整体 v00 预计 **<1%**，且增加 icache 压力，**不采用**；4-tap 不如现有 5-tap，K=5 已是单次 5-tap。
- **B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**；默认 v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**。剩余：5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、Pad 闭包 2.9%；在“不做 INT8/量化、不写汇编、不改模型/音质、5x16 已用 13/16 YMM”约束下，继续安全小优化预期 **<1–2%**；**B 方案已到上限**。已排除/无收益：worker 池、K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、PGO、SDP 裁剪。
- **维持**：TTS no-go、ASR 当前 no-go 切生产；生产仍 Python；未切。若再明显提速只能 A（INT8+VNNI/汇编，质量风险，用户未选）或 C++/ORT；用户当前选择 B，故停在 B 上限。
- **N150**：本轮无新 N150 预览、无新二进制；最新仍 SIMD `4eee82f6…5defed`：TTS `。` 0.424s、v00 **1.317s**（RTF≈1.29，仍约 1.3x 实时，不要写已实时）、流式 1.446s；ASR 2s 0.903s（RTF 0.452）、13.6s 5.823s（0.428）、42s 19.298s（0.459）；RSS 1.971/2.405/3.083/3.366GB；无 OOM；预览已停止、生产 10300/7860/三服务/settings 未变；未切生产。旧阶段数值保留为历史并标注。

### 测试与文档（第十三阶段）

- 本轮仅文档变更，无代码/测试变更（HEAD `a57ed14`）；第十二阶段测试结果仍为最新：默认全量 exit 0（STT 约 **26.53s**）、`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **9.25s**）、`go vet`/`go build`/`git diff --check` 通过；`noop_cast_test.go`、`pad_parallel_test.go` 为第十二阶段既有测试。
- 文档同步：`README.md`、`tts/melotts/README.md`、`docs/MODEL_SPECIALIZATIONS.zh-CN.md`、本 CHANGELOG（B 扩展失败实验、B 上限、当前 profile、N150 仍 4eee、无新代码/新二进制）；`cmd/wyoming-bridge/deploy/README.md` 同步简要说明。未改源码/`stt/sensevoice`/`Operators.md`/`docs/TTS_GRAPH_ANALYSIS.zh-CN.md`；未 commit。

## 2026-12-24（第十二阶段收尾：B 方案低风险优化、N150 第十二阶段预览）

### B 方案低风险优化（已落地；用户选 B，安全小优化、不做 INT8/汇编）

- **同类型 Cast / 单输入 Concat 清理**：新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`），pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`；保守静态类型推断，仅删除源/目标类型相同且非图输出的 Cast、单输入 Concat；异类型、类型未知、图输出一律保留；测试 `internal/optimize/noop_cast_test.go`（int64 同型、bool 同型、float→int64 保留、未知类型保留、图输出保留、单输入 Concat）。TTS 静态扫描约 **303 个同类型 Cast、1 个单输入 Concat**；**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。
- **Pad 并行**：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel(len(out), workers, ...)` 按输出区间并行；`padParallelMin=2048`；`activeActConfig.ParallelOpsWorkers()` 优先，否则 `GOMAXPROCS`；`UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；新增 `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）。直接测 TTS 154 个 Pad：v00 串行 **18.22ms** → 并行 **9.68ms**；TTS ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。
- **非 same-shape `binaryOp.func4` 未改**：实测 v00 仅 124 次/累计 2.59ms（约 0.6%），短句 248 次/1.79ms；降阈值收益 <0.5%，停止。**共享 bias 广播已在 `289a271`**（每行 low/high 合并，5x16 每 tile 10→5 次），本轮无新内核改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 更慢已停。
- **本轮最后本机（含折叠 + noop + Pad）**：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding 438.6ms；harness 366–413ms）；短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**。**B 方案剩余可叠加空间估计 <3–5%；不做 INT8/汇编（用户选了 B）。** 旧 profile 仍标注为 TTS 第八阶段，本轮未重跑。

### N150 第十二阶段最新预览（非生产，已结束）

- 最新 SIMD SHA **`4eee82f6…5defed`**（同轮默认 `f024f404…12152f`，本轮未 N150 实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭；生产 HTTP 200/服务 active；**未切生产**。结果：TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%）、流式 **1.446s**；ASR 2s **0.903s**（RTF 0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），文本全匹配（42s 3× 逐字），FAILURES 0；峰值 RSS：TTS v00 后 1.971GB、流式后 2.405GB、13.6s 后 3.083GB、42s 后 **3.366GB**；无 OOM。**TTS 仍约 1.3x 实时；ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa；TTS no-go / ASR 当前建议 no-go 切生产维持；用户选 B（安全小优化、不做 INT8/汇编）。** **本机 B 方案收益与 N150 不同步，不要写 N150 因 B 方案显著变快；N150 v00 较上一版约 −8%。**
- 与现网 Python 同模型对比：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 最新 0.424/1.317s 仍慢于 Python；sherpa-onnx 2.0.4 C++ N150 4 线程 2s 0.144–0.154s、13.6s 0.889–0.970s，与 Go 一致，仍明显快于 Go；纯 Go 约束下不再重构 matmul 内核；详见 `stt/sensevoice/QA.md`。
- 上一版 `f6fe39b4…`（阶段十一）预览历史：TTS `。` 0.435s / v00 1.432s / 流式 1.421s；ASR 0.931/6.131/20.273s；RSS 1.983/2.390/3.120/3.406GB；更早 `02f2df2c…`（阶段十）：TTS 0.455/1.411/1.477s；ASR 0.944/7.027/21.083s；RSS 1.998/2.380/3.118/3.404GB；阶段九 `1ef1d24b…`：TTS 0.461/1.444/1.505s；ASR 0.934/6.104/20.380s；RSS 1.996/2.389/3.121/3.404GB；阶段八 `511a91c9…`：TTS 0.472/1.540/1.622s；ASR 0.932/6.308/20.454s；RSS 1.987/2.401/3.118/3.402GB。**最新 `4eee82f6…` 未重复语料/混合/并发/变体测试；最新默认 `f024f404…` 未 N150 实测**。
- ASR 五语种回归/混合/回滚准备仍基于更早 `511a91c9…`：7 个 WAV 3/7 相同、4/7 不同；混合与 `$LOCAL_WORK-backup-phase8/` 六项 sha OK（旧 binary `717ba08b…e7c83`）、回滚命令 `n150-asr-regression.md` §4.2（未入库；未执行 systemctl）；**ASR 当前建议 no-go 切生产、TTS no-go 维持**（仅强需求去依赖时非关键小流量灰度、保留 FunASR 回滚；不整体切双 go）。

- 旧阶段记录（第九/十阶段）中的“Pad 并行未合入/未验证”为当时状态；第十二阶段 B 方案已落地（见上），不再视为未合入。旧阶段数值保留为历史并标注。

### 测试与文档（第十二阶段）

- 本轮验证：默认全量 `go test ./...` exit 0（STT 默认约 **26.53s**）；`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **9.25s**）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；新增 `noop_cast_test.go`、`pad_parallel_test.go`；`tts-e2e` 与 ORT maxAbs 3.69921e-6 / bit-identical 已记录到 `tts/melotts/README.md` 与本 CHANGELOG。
- 文档同步：`README.md`（B 方案、N150 第十二阶段、剩余项/INT8 未选、图分析链接、测试/QA/回滚引用）；`tts/melotts/README.md`；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`；`cmd/wyoming-bridge/deploy/README.md`（§5.1 第十二阶段预览、上一版 f6fe/更早 02f2/1ef1/511a 历史、§6/§7/§8）；本 CHANGELOG。`docs/TTS_GRAPH_ANALYSIS.zh-CN.md` 报告内容未改，仅链接引用；未改源码/`stt/sensevoice` 文件/`Operators.md`；旧阶段数值保留为历史并标注；未 commit。

## 2026-12-24（第十一阶段收尾：TTS 图优化 ConstantOfShape/Exp、N150 第十一阶段预览、图分析归档/剩余项）

### TTS 图优化（第十一阶段，已落地；通用 ONNX）

- `internal/optimize/general.go` 将 `ConstantOfShape`、`Exp` 加入 `foldableOps`，`fold_constants` 可折叠常量形状掩码（TTS 图约 **216 个 ConstantOfShape + 1 个 Exp**）；新增 `TestFoldConstantsConstantOfShapeAndExp`（`internal/optimize/passes_test.go`）；**通用 ONNX 优化、不按模型名**。
- 本机 `tts-e2e` 零噪声 v00 **438.6ms**（优化前约 450–487ms）；harness 多次 **406/416/425ms**（约 **−8～10%**）；短句 `。` **147.8ms**（优化前 157.8ms）；与优化前 Go 输出 **bit-identical**（maxAbs old-vs-new=**0**）；与 ORT maxAbs 仍 **3.69921e-6**；**默认构建本轮未单测**；旧 profile 仍标注为 TTS 第八阶段，本轮未重跑。
- **N150 v00 1.432s（上一版 1.411s，约 +1.5%，轮次噪声/无明确 v00 收益）**，短句 0.435s（上一版 0.455s）、流式 1.421s（上一版 1.477s）；**本机收益与 N150 不同步，不要写 N150 v00 因图优化显著变快**；N150 TTS 仍约 1.4x 实时，不要写已实时。
- **剩余低风险项**：同类型 `Cast` 303 个、单输入 `Concat` 1 个（图清理合计预计 **≤1.05–1.15x**，不建议单独排轮）、Pad/binary 并行（需重新验证）、INT8 需用户决定。图分析归档 [docs/TTS_GRAPH_ANALYSIS.zh-CN.md](TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、K11+7+3 91.2%、唯一 2x 路径为 INT8 W8A8、质量风险高；未改报告内容）。

### N150 第十一阶段最新预览（非生产，已结束）

- 最新 SIMD SHA **`f6fe39b4…9c1b75`**（同轮默认 `0c3a097c…c401a2`，本轮未 N150 实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭；生产 HTTP 200/服务 active；**未切生产**。结果：TTS `。` **0.435s**、v00 **1.432s**（1.022s 音频，**RTF≈1.40，仍约 1.4x 实时，不要写已实时**；上一版 1.411s，约 +1.5%，轮次噪声/无明确 v00 收益）、流式 **1.421s**；ASR 2s **0.931s**（RTF 0.466）、13.6s **6.131s**（0.451）、42s **20.273s**（0.483）——较上一轮 0.944/7.027/21.083 回落/略快（轮次/热态波动）；文本全匹配（42s 3× 逐字），FAILURES 0；峰值 RSS：TTS v00 后 1.983GB、流式后 2.390GB、13.6s 后 3.120GB、42s 后 **3.406GB**；无 OOM。**TTS 仍约 1.4x 实时；ASR 仍约实时（RTF≈0.45–0.48）但慢于 FunASR/sherpa；TTS no-go / ASR 当前建议 no-go 切生产维持。**
- 与现网 Python 同模型对比：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 最新 0.435/1.432s 仍慢于 Python；sherpa-onnx 2.0.4 C++ N150 4 线程 2s 0.144–0.154s、13.6s 0.889–0.970s，与 Go 一致，仍明显快于 Go；纯 Go 约束下不再重构 matmul 内核；详见 `stt/sensevoice/QA.md`。
- 上一版 `02f2df2c…`（阶段十）预览历史：TTS `。` 0.455s / v00 1.411s / 流式 1.477s；ASR 0.944/7.027/21.083s；RSS 1.998/2.380/3.118/3.404GB；更早 `1ef1d24b…`（阶段九）：TTS 0.461/1.444/1.505s；ASR 0.934/6.104/20.380s；RSS 1.996/2.389/3.121/3.404GB；阶段八 `511a91c9…`：TTS 0.472/1.540/1.622s；ASR 0.932/6.308/20.454s；RSS 1.987/2.401/3.118/3.402GB。**最新 `f6fe39b4…` 未重复语料/混合/并发/变体测试；最新默认 `0c3a097c…` 未 N150 实测**。
- ASR 五语种回归/混合/回滚准备仍基于更早 `511a91c9…`：7 个 WAV 3/7 相同、4/7 不同；混合与 `$LOCAL_WORK-backup-phase8/` 六项 sha OK（旧 binary `717ba08b…e7c83`）、回滚命令 `n150-asr-regression.md` §4.2（未入库；未执行 systemctl）；**ASR 当前建议 no-go 切生产、TTS no-go 维持**（仅强需求去依赖时非关键小流量灰度、保留 FunASR 回滚；不整体切双 go）。

### 测试与文档（第十一阶段）

- 本轮验证：默认全量 `go test ./...` exit 0（STT 默认约 **25.86s**）；`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **8.86s**）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；新增/更新 `TestFoldConstantsConstantOfShapeAndExp`（`internal/optimize/passes_test.go`）；`tts-e2e` 与 ORT maxAbs 3.69921e-6 / bit-identical 已记录到 `tts/melotts/README.md` 与本 CHANGELOG。
- 文档同步：`README.md`（图优化、N150 第十一阶段、剩余低风险项/INT8、图分析链接、测试/QA/回滚引用）；`tts/melotts/README.md`；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`；`cmd/wyoming-bridge/deploy/README.md`（§5.1 第十一阶段预览、上一版 02f2/更早 1ef1/511a 历史、§6/§7/§8）；本 CHANGELOG。`docs/TTS_GRAPH_ANALYSIS.zh-CN.md` 报告内容未改，仅链接引用；未改源码/`stt/sensevoice` 文件/`Operators.md`；旧阶段数值保留为历史并标注；未 commit。

## 2026-12-24（第十阶段收尾：TTS 第九阶段部分落地 K=5/广播合并、N150 TTS 变体 A/B、第十阶段预览、opset 18 第九批）

### TTS 第九阶段（部分落地：K=5 展开 + bias 广播合并；Pad 并行未合入）

- `gemm` 增加 **K=5 展开**（含 2x16/1x16 等既有路径）、**bias 广播 low/high 合并**；保留的 gemm 改动默认启用，maxAbs 仍 v00 3.69921e-6 / `。` 7.74e-8 / `a。` 7.31e-8；默认+SIMD 全量测试通过。
- 本机最新测 `/tmp/tts-v00-s9k5` **455ms**、`-s9bm` **487ms**、`-s9pad` **450ms**（host 有波动；上阶段 450–483ms），**无明确可复现提升**；N150 最新 v00 **1.411s**（上一版 1.444s，约 −2.3%，含轮次噪声）。**K=5 展开/广播合并在本机与 N150 仅 0–2% 级，未显著改变 RTF。**
- **未保留/未合入**：Pad 并行（`padDenseWithMode` 并行、`pad_parallel_test.go`）因 simd-design subagent 在收尾前失败未验证，工作树已恢复；**不要写 Pad 并行已落地**。`GOAMD64=v3`、窄尾、4 行、并行阈值均无净收益。
- 本机表内最近完整实测仍为 TTS 第八阶段：v00 默认 3.73–3.99s / SIMD 450.0ms（436–483ms）、`。` 157.8ms、`a。` 168.7ms；`。`/`a。` 本轮未重测。TTS v00 在 N150 仍约 1.4x 实时，不要写已实时。

### N150 TTS 构建变体 A/B/C/D/E（tts-analysis，干净 `3d98c26` 副本；已清理）

- 当前默认（`conv1dTapNarrowTailsEnabled=false`、`conv1dTap5RowsEnabled=true`、`conv1dParallelMinWork=500000`、`GOAMD64=v1`）**仍是最好的/并列最好**；相对干净 base：A 窄尾 v00 +0.8%、B 4 行 +6.3%、C 并行阈值 200k +0.2%、D `GOAMD64=v3` +2.2%、E A+C +1.3%；相对当前默认 A/C/E v00 慢 0.5–1.6%、短句差 −0.6%~+0.8%（噪声级）；B 明确慢 6.3%；D 无稳定收益；**不改默认/不为 N150 特化**。
- 热态数据：当前默认 `。` 0.4880/0.4668s、v00 1.5269/1.4924s（同轮 lead 0.461/1.444）；干净 base `。` 0.4991/0.4684s、v00 1.5316/1.4977s；TTS-only 峰值 1.69–2.11GB、最低 avail 4669–5074MB、无 OOM；变体 SHA 与完整记录见 `$LOCAL_WORK/n150-tts-variants-phase9.md`（未入库，描述性引用）；**最新 `02f2df2c…` 未重复变体测试**。

### N150 第十阶段最新预览（非生产，已结束）

- 最新 SIMD SHA **`02f2df2c…d260ce`**（同轮默认 `98a5e5c4…3d69ac`，本轮未 N150 实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭；生产 HTTP 200/服务 active；**未切生产**。结果：TTS `。` **0.455s**、v00 **1.411s**（1.022s 音频，**RTF≈1.38，仍约 1.4x 实时，不要写已实时**；上一版 1.444s，约 −2.3% 含轮次噪声）、流式 **1.477s**；ASR 2s **0.944s**（RTF 0.472）、13.6s **7.027s**（0.517）、42s **21.083s**（0.502）——**本轮较上一轮 0.934/6.104/20.380 略慢（轮次/热态波动，如实记录）**，文本全匹配（42s 3× 逐字），FAILURES 0；峰值 RSS：TTS v00 后 1.998GB、流式后 2.380GB、13.6s 后 3.118GB、42s 后 **3.404GB**；无 OOM。**TTS 仍约 1.4x 实时；ASR 仍约实时（RTF≈0.47–0.52）但慢于 FunASR/sherpa。**
- 与现网 Python 同模型对比：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 最新 0.455/1.411s 仍慢于 Python；sherpa-onnx 2.0.4 C++ N150 4 线程 2s 0.144–0.154s、13.6s 0.889–0.970s，与 Go 一致，仍明显快于 Go（此前约 6–6.6×；本轮 ASR 较慢，倍率随轮次/热态波动）；纯 Go 约束下不再重构 matmul 内核；详见 `stt/sensevoice/QA.md`。
- 上一版 `1ef1d24b…`（阶段九）预览历史：TTS `。` 0.461s / v00 1.444s / 流式 1.505s；ASR 0.934/6.104/20.380s；RSS 1.996/2.389/3.121/3.404GB；阶段八 `511a91c9…` 预览历史：TTS `。` 0.472s / v00 1.540s / 流式 1.622s；ASR 0.932/6.308/20.454s；RSS 1.987/2.401/3.118/3.402GB。**最新 `02f2df2c…` 未重复语料/混合/并发/变体测试；最新默认 `98a5e5c4…` 未 N150 实测**。
- ASR 五语种回归/混合/回滚准备仍基于更早 `511a91c9…`：7 个 WAV 3/7 相同、4/7 不同；混合与 `$LOCAL_WORK-backup-phase8/` 六项 sha OK（旧 binary `717ba08b…e7c83`）、回滚命令 `n150-asr-regression.md` §4.2（未入库；未执行 systemctl）；**ASR 当前建议 no-go 切生产、TTS no-go 维持**（仅强需求去依赖时非关键小流量灰度、保留 FunASR 回滚；不整体切双 go）。

### opset 18 第九批（已落地）

- **Cast 宽整型目标** `uint16`/`int16`/`uint32`/`uint64`（`internal/ops/cast_wide.go` + `unary.go`）；新增整型源 `int16`/`uint16`/`uint32`/`uint64` 接入既有目标；int→int 截断回绕；float→宽整型保留 saturate 偏差、`uint64 >= 2^64` 特判 `MaxUint64`；`CastLike` 自动支持；f16/bf16 仍显式错误。
- **BitwiseAnd/Or/Xor 多向广播**（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 个整型全测；`BitwiseNot` 逐元素）；测试 `cast_wide_test.go`、`bitwise_broadcast_test.go`。
- 剩余：f16/bf16/f8、float→int saturate 偏差、`saturate` analysis 版本检查、BitShift 非 uint8、Scatter 类型矩阵、ConvTranspose 普通显式 pads 的 2D `output_padding`、GroupNorm 非 f32、版本化注册/矩阵。`Operators.md` 统计保持 **198 / ✅165 / ❌33 / Test ✅124**。

### 测试与文档（第十阶段）

- 本轮验证：默认全量 `go test ./...` exit 0（STT 默认约 **26.48s**）；`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **8.81s**）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。新增 `cast_wide_test.go`、`bitwise_broadcast_test.go`；`convtranspose_validate_test.go`、`groupnorm_validate_test.go` 已在第八批。
- 文档同步：`README.md`（TTS 第九阶段部分落地、N150 TTS 变体、第十阶段预览、ASR 本轮略慢如实记录、opset 第九批、测试/QA/回滚引用）；`tts/melotts/README.md`；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`；`Operators.md`（Cast/Bitwise；统计不变）；`cmd/wyoming-bridge/deploy/README.md`（§5.1 第十阶段预览、变体、上一版 1ef1/更早 511a 历史、§6/§7/§8）；本 CHANGELOG。旧阶段数值保留为历史并标注；未改源码/其它包 README/QA；未 commit。

## 2026-12-24（第九阶段收尾：TTS bias 融合/3 行尾、ASR 五语种回归/回滚准备、opset 18 第八批、N150 最新预览）

### TTS 第八阶段：bias 融合 + 3 行尾 + K 循环展开（已落地）

- **bias 融合进 24 个 tap/K1 内核**（签名加 bias；累加器从 0 开始、store 前在寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与 scratch clear）；**maxAbs 逐位不变**。
- **3 行尾内核 3x16/3x8/3x4**；2x16/1x16 与 8 列尾内核 K 循环按 3 展开（3x16 含 K=3 特化）。
- **本轮未做 Pad/binary/小 OC ConvTranspose 并行**（单点 <2%、wall <1–2%，范围外，停止）；**`GOAMD64=v3` 本机无稳定收益，不改默认构建**。N150 A/B 候选：`conv1dTap5RowsEnabled=true`、`conv1dK1FastKernelEnabled=true`、`conv1dTapNarrowTailsEnabled=false`、`conv1dParallelMinWork=500000`。
- 本机最新（零噪声；与 ORT）：v00 **默认 3.73–3.99s / SIMD 完整 450.0ms（多次 436–483ms）**（上阶段 515ms，约 **−12.6%**；maxAbs 默认 8.77e-6 / SIMD **3.69921e-6**）；`。` **默认 1.068–1.070s / SIMD 完整 157.8ms（多次 149–166ms）**（上阶段 176.6ms，约 −10.6%；maxAbs 7.74e-8）；`a。` **默认 1.214–1.252s / SIMD 168.7ms**（上阶段 184.4ms，约 −8.5%；maxAbs 7.31e-8）。相对最初：v00 SIMD 约 **105x**（47.3s→0.45s）、短句约 **74x**（11.7s→0.158s）；当前默认 v00 约为当前 SIMD 的 **8.3–8.9x**、短句约 **6.8x**、`a。` 约 **7.2–7.4x**。
- 当前 profile：`conv1dTap5x16F32` **61.47% flat / 72.48% cum**、BroadcastFloat32x8 **10.09%**（含 A/bias 广播）、Pad **3.67%**、StoreSlice **3.67%**（从 14.4% 降下）、microKernel4x16 **1.83%**、binaryOp.func4 **0.92–1.83%**、3x16/4x16 各 **0.92%**、Load **1.83%**、ConvTranspose+col2im **~1.8%**、runtime/GC 其余；平均核数本轮未提升（宿主受干扰 **2.05–2.61 核**；N150 2.74）。剩余上限：5x16 cum 72.5%、Broadcast ~10%（bias 广播可合并每行一次，<1%）、行尾 5–7%、Pad/binary 串行 3–5%（wall <1–2%）；**450ms 接近 5x16 FMA+store+必要 load/broadcast 下限**；下一步可试共享 bias 广播、5x16 K=5 专用展开、Pad/binary 并行、N150 `GOAMD64=v3`/窄尾/并行阈值组合；更大提升需算法级或 int8/专用内核。**N150 TTS v00 仍约 1.4x 实时，不要写已实时。**

### N150 第九阶段最新预览（非生产，已结束）

- 最新 SIMD SHA **`1ef1d24b…4277f5`**（同轮默认 `fd1c5e71…d4ba6`，本轮未 N150 实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭；生产 HTTP 200/服务 active；**未切生产**。结果：TTS `。` **0.461s**、v00 **1.444s**（1.022s 音频，**RTF≈1.41，仍约 1.4x 实时，不要写已实时**；上一版 1.540s，约 −6.2%）、流式 **1.505s**；ASR 2s **0.934s**（RTF 0.467）、13.6s **6.104s**（0.449）、42s **20.380s**（0.485），文本全匹配（42s 3× 逐字），FAILURES 0；峰值 RSS：TTS v00 后 1.996GB、流式后 2.389GB、13.6s 后 3.121GB、42s 后 **3.404GB**；无 OOM。**TTS 仍约 1.4x 实时；ASR 已实时但慢于 FunASR/sherpa。**
- 与现网 Python 同模型对比：Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 最新 0.461/1.444s 仍慢于 Python；sherpa-onnx 2.0.4 C++ N150 4 线程 2s 0.144–0.154s、13.6s 0.889–0.970s，与 Go 一致，比 Go 快约 6–6.6×；纯 Go 约束下不再重构 matmul 内核；详见 `stt/sensevoice/QA.md`。

### ASR 五语种回归 + 混合 + 回滚准备（上一版 `511a91c9…`；非最新 `1ef1d24b…`；已清理）

- 7 个 WAV（`zh/en/ja/ko/yue` + `zh_2s`/`zh_13_6s`，上传 `/tmp/asr-regression/`，未覆盖模型目录），FunASR HTTP 8001 vs 纯 Go 混合预览 `http TTS + go ASR`：**3/7 相同、4/7 不同**。`zh.wav` 同；`en.wav` FunASR `gold` vs Go int8 `code`（int8 退化，明确差异）；`ja.wav` 有差异（此前 fp32/Go 同样）；`ko.wav` FunASR 词内空格异常 vs Go 正常；`yue.wav` 同；`zh_2s.wav` FunASR `开放时间` vs Go `开饭时间`（FunASR PyTorch vs sherpa-onnx ONNX 管线差异）；`zh_13_6s.wav` 同（66 字）。耗时：FunASR 0.262–1.517s、Go 1.026–5.662s（Go 稳态慢 3.7–4.4×；FunASR 服务已运行、非真正冷启动；Go 首次 1.058s/warm 1.026s）；**不是 CER/WER 评测，仅 7 条样本，不能推断整体质量**。
- 混合：`http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）、VmHWM 2,975.1MB / 最低 avail 3,890.5MB（含 13.6s Go ASR）；`go TTS + http ASR` TTS 短 0.558s / v00 1.624s、ASR 0.492s（`开放时间`）、HWM 1,152.9MB / avail 5,712.2MB；两方向可用、无 OOM/重启。
- 回滚备份：N150 `$LOCAL_WORK-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `$LOCAL_WORK/n150-asr-regression.md` §4.2（未入库；未执行任何 systemctl 改动）；生产仍 HTTP、未切；**最新 `1ef1d24b…` 未重复语料/混合/并发测试；最新默认 `fd1c5e71…` 未 N150 实测**。
- **go/no-go 更新：ASR 从此前“有条件 go”收紧为“当前建议 no-go 切生产”**（`en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 3.7–4.4×）；仅保留“若强需求去 Python/PyTorch 依赖”时以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，**不整体切双 go**；TTS no-go 维持。

### opset 18 第八批（已落地）

- **ConvTranspose `auto_pad`/`output_shape` 校验/实现**（新 `internal/ops/convtranspose_validate.go`，`opConvTranspose` 入口调用校验；`NOTSET`/`SAME_UPPER`/`SAME_LOWER`/`VALID`、与 pads 冲突报错、`VALID+output_shape` 报错、SAME 公式含 `output_padding`/`output_shape`、`output_shape` 反推 pads 并忽略显式 pads、不可达/长度/非正报错；analysis conflict；**已知普通显式 pads 的 2D `output_padding` `[h,w]` `normalizePads` 解释问题仍列剩余，未改性能路径**）。
- **GroupNormalization 校验与语义修正**（`internal/ops/groupnorm_validate.go`、`norm_extra.go`；X/scale/bias f32、三输入、`num_groups>0` 且整除 C、scale/bias 形状一致；v18–20 `[num_groups]`、v21+ `[C]`、未知版本兼容；`stash_type` v<21 携带报错、v21+ 仅 1；**修正 `[num_groups]` 按组展开到 `[C]` 后再算，非均匀 scale/bias 对齐 ORT**；测试 `convtranspose_validate_test.go`、`groupnorm_validate_test.go`）。
- 剩余：普通显式 pads 的 2D `output_padding` 修正、Bitwise 广播/BitShift 非 uint8、Cast 宽整型/f16/bf16、Scatter 类型矩阵/广播、版本化注册/矩阵。`Operators.md` 统计保持 **198 / ✅165 / ❌33 / Test ✅124**。

### 测试与文档（第九阶段）

- 本轮验证：默认全量 `go test ./...` exit 0（STT 默认约 **26.28s**）；`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **8.50s**）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。新增/扩展测试：`convtranspose_validate_test.go`、`groupnorm_validate_test.go`、`conv1d_tap_fastpath_test.go`（bias 融合/3 行尾/无 bias/padded/K1）。
- 文档同步：`README.md`（TTS 第八阶段、N150 第九阶段、ASR 五语种回归/混合/回滚准备、ASR no-go 收紧、opset 第八批、测试/QA/回滚引用）；`tts/melotts/README.md`；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`；`Operators.md`（ConvTranspose/GroupNormalization；统计不变）；`cmd/wyoming-bridge/deploy/README.md`（§5.1 最新预览、上一版回归/混合、§6/§7/§8）；本 CHANGELOG。旧阶段数值保留为历史并标注；未改源码/其它包 README/QA；未 commit。

## 2026-12-24（第八阶段收尾：TTS 5x16/K=1 专用内核/K 展开、ASR QA/参照、opset 18 第七批、N150 最新预览/并发）

### TTS 第七阶段：5x16 融合内核 + K=1 专用无内层循环内核 + K 3-tap 展开（已落地）

- **5x16 融合内核**（含 5x8/5x4）：10 YMM 累加器 + 2B + 1A = **13 个寄存器**；`conv1dTapGroupSize` 自适应行分组，默认 **5 行**（`conv1dTap5RowsEnabled` 默认 true）；5 行组不足以填满 worker 时回退 4 行。
- **K=1 专用无内层循环内核**：`conv1dK1Tap5x16/4x16/2x16/1x16` 等（`conv1dK1FastKernelEnabled` 默认 true）；无 `for k`、无 im2col/B panel/权重打包。
- **K 循环按 3 tap 展开**：K=3 原本已展开；K=5/7/11 通用分支每次展开 3 tap，保持 (ic,k) 顺序。
- **本轮未新增并行代码**：`addBias` 已按行并行、ConvTranspose col2im 已按 ocPerGroup 并行、binary same-shape 已并行；低 OC 列拆分收益小未做；Pad/非 same-shape binary/小 OC ConvTranspose 仍串行。**`GOAMD64=v3` 本机无稳定收益，不改默认构建**。N150 A/B 候选开关：`conv1dTap5RowsEnabled=true`、`conv1dK1FastKernelEnabled=true`、`conv1dTapNarrowTailsEnabled=false`、`conv1dParallelMinWork=500000`。
- 本机最新（零噪声；与 ORT）：v00 `你好世界。` **默认 3.80–3.99s / SIMD 完整 515ms（多次 489–524ms）**（上阶段 564–584ms，约 **−8.7%**；maxAbs 默认 8.77e-6 / SIMD **3.699e-6**）；`。` **默认 1.039–1.124s / SIMD 完整 176.6ms（多次 173–174ms）**（上阶段 186.5–196.4ms，约 −5.3%；maxAbs 7.74e-8）；`a。` **默认 1.171–1.357s / SIMD 184.4ms**（上阶段 205.8ms，约 −10.4%；maxAbs 7.31e-8）。相对最早：v00 SIMD 约 **92x**（47.3s→0.515s）、短句约 **66x**（11.7s→0.177s）；当前默认 v00 约为当前 SIMD 的 **7.4x**、短句约 **6x**。
- 当前热点：`conv1dTap5x16F32` **58.4% flat / 70.4% cum**、`StoreSlice` **14.4%**、Broadcast 4.0%、2x16 3.2%/4.8%、4x16 2.4%、binaryOp.func4 1.6%、ConvTranspose col2im 1.6%、Pad 1.6%、addBias 0.8%、K1 5x16 0.8%、5x8 0.8%；平均 **2.57 核**（宿主有干扰；N150 之前 2.74）。剩余：Store 14.4%、行尾 2x16/4x16 ~5.6%、非 conv 小 op 约 5%、并行度受小 op/依赖链限制；下一步可试 5x16 store 融合、3x16 行尾、bias 融合、并行化 Pad/binary/小 OC ConvTranspose、持久 worker pool。**N150 TTS v00 仍约 1.5x 实时，不要写已实时。**

### N150 第八阶段最新预览 + 与现网 Python/sherpa 对比（非生产，已结束）

- **最新预览**：最新 SIMD SHA **`511a91c9…c239b`**（同轮默认 `83af9c95…158d`，本轮未单独 N150 实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭；生产 HTTP 200/服务 active；**未切生产**。结果：TTS `。` **0.472s**、v00 **1.540s**（1.022s 音频，**RTF≈1.51，仍约 1.5x 实时，不要写已实时**；上一版 1.753s，约 −12%）、流式 **1.622s**；ASR 2s **0.932s**（RTF 0.466）、13.6s **6.308s**（0.464）、42s **20.454s**（0.487），2s/13.6s/42s 文本全匹配（42s 3× 标准文案逐字一致），FAILURES 0；峰值 RSS：TTS v00 后 1.987GB、流式后 2.401GB、13.6s 后 3.118GB、42s 后 **3.402GB**；无 OOM。**TTS 仍约 1.5x 实时，TTS no-go 维持；ASR RTF≈0.46–0.49（仍慢于 FunASR/sherpa）。**
- **与现网 Python 同模型对比（TTS）**：Python `melo-tts-api` 加载同一 `model.onnx`（sha256 `bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d`）；Python TTS `。` 0.179s、v00 0.696s（RTF≈0.68）；Go 最新 0.472/1.540s 仍慢于 Python（约 2.6x/2.2x）；**不是不同模型**。
- **ASR QA/参照（已落地；详见 `stt/sensevoice/QA.md`）**：N150 生产 `/opt/tts/bin/python` 的 sherpa-onnx 2.0.4 C++/ORT 用同一 `/opt/asr-go/models/sensevoice/model.int8.onnx` + tokens：`zh_2s.wav` → **`开饭时间`**、13.6s → 标准 66 rune，与 Go 一致；本机 Go fp32 2s 也 `开饭时间`。**`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug；Go 与 sherpa C++ 文本一致。** sherpa C++ N150 4 线程：2s **0.144–0.154s**、13.6s **0.889–0.970s**；Go 最新 2s **0.932–0.979s**、13.6s **6.141–6.308s**，约慢 **6–6.6×**；N150 支持 AVX-VNNI 但 Go 1.26 `archsimd` 无可用的 uint8×int8 VNNI 封装；纯 Go 约束下内核已接近上限，**不再重构 matmul 内核**。本机 QA：`test_wavs` 5 个样本 fp32/int8 一致（en 已知 `gold`→`code`）；原始 `Recognizer` 对 2s 数字静音输出 `그`（三路一致）；`LongTranscriber` 静音返回空文本；42s 分段本地 5 段/198 rune、VmHWM **2,975.8MB**、5.490s（宿主有 TTS 干扰，仅参照）；N150 2s/13.6s/42s 文本全匹配。
- **建议**：ASR **仅“有条件 go”**，定位为去 Python/PyTorch 依赖/回退，不以性能为理由；需生产语料 CER/WER/关键词回归、保留 FunASR 与回滚、VAD/≤10s、MemoryHigh/MemoryMax、切换/回滚演练；TTS no-go；不整体切双 go；当前未切生产。

### 最新并发/默认/混合（上一版 `1b49cb35…`/`23c6f05e…`；非最新；已清理）

- 使用上一版二进制（SIMD `1b49cb35…2fac51`、default `23c6f05e…5607`），**非最新 `511a91c9…`/`83af9c95…`**；**最新未重复并发/默认/混合，最新默认 `83af9c95…` 未 N150 实测**。同预览端口/settings、`GOMEMLIMIT=3GiB GOMAXPROCS=4`、双 go/int8/VAD。
- SIMD 2TTS+2ASR：TTS 短 **1.007s**、v00 stream **3.868s**、ASR 2s **2.253/4.285s**（`开饭时间`），墙钟 **4.286s**，VmHWM **2,397.9MB**，最低 avail **4,458.0MB**；42s ASR+短 TTS：ASR **17.360s**（198 字逐字一致）、TTS **0.802s**，墙钟 **17.363s**，HWM **3,031.6MB**，avail **3,821.2MB**。
- 默认 `23c6f05e…`：TTS 短 **1.999s**、v00 **8.031s**、ASR 2s **1.546s**、42s **32.836s**，HWM **3,395.1MB**，avail **3,522.1MB**。
- 混合：go TTS+http ASR（TTS 0.592s、ASR 0.853s；FunASR `开放时间`）；http TTS+go ASR（TTS 0.284s、ASR 1.918s；`开饭时间`）；无 OOM/协议 bug。上一版阶段七预览历史：TTS `。` 0.506s/v00 1.753s/流式 1.855s、ASR 0.979/6.141/20.563s、RSS 1.996/2.402/3.122/3.412GB；更早 `2c1a…`/`8d7e…` 为历史。详见 deploy §5.1 与 `$LOCAL_WORK/`。

### opset 18 第七批（已落地）

- Resize nearest_mode tie 规则修正：`round_prefer_floor` 默认 frac==0.5 取小、`round_prefer_ceil` 取大、`floor`/`ceil`、未知模式报错；Resize-10 无 `nearest_mode`、nearest 等价 floor/asymmetric、忽略 v10 `nearest_mode` 属性；Upsample-9 共享路径改 asymmetric+floor（scale=2 不变、小数 scale 更正确）。
- ScatterElements/ScatterND reduction 版本/取值校验（v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错）；ScatterElements 支持 int32/int64 indices、负索引、越界/rank/axis/updates shape/dtype 校验；ScatterND 接 reduction 校验；analysis 增加版本/取值 conflict 用例；测试 `resize_nearest_test.go`、`scatter_validation_test.go`。
- 剩余：Cast uint16/int16/uint32/uint64/f16/bf16、Scatter 类型矩阵/广播、GroupNorm 校验、ConvTranspose `auto_pad` / `output_shape` 校验、Bitwise 广播、BitShift 非 uint8、版本化注册/矩阵。`Operators.md` 统计保持 **198 / ✅165 / ❌33 / Test ✅124**。

### 测试与文档（第八阶段）

- 本轮验证：默认全量 `go test ./...` exit 0（STT 默认约 **26.98s**）；`GOEXPERIMENT=simd` 全量 exit 0（STT 约 **8.57s**）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。新增/更新测试：`conv1d_tap_fastpath_test.go`（5x16/5 行/K1 专用/K 展开）、`resize_nearest_test.go`、`scatter_validation_test.go`；`stt/sensevoice/QA.md` 记录 QA/参照。
- 文档同步：`README.md`（TTS 第七阶段、N150 第八阶段、并发/默认/混合标注、ASR QA/`开放时间` 归因修正、Python/sherpa 对比、go/no-go、opset 第七批、测试/QA 链接）；`tts/melotts/README.md`；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`；`Operators.md`（Resize/Upsample/Scatter；统计不变）；`cmd/wyoming-bridge/deploy/README.md`（§5.1 最新预览、Python/sherpa、上一版并发、§6/§7/§8、QA）；本 CHANGELOG。旧阶段数值保留为历史并标注；未改源码/其它包 README/QA；未 commit。

## 2026-12-24（第七阶段收尾：TTS 1×1 conv 接入 tap、ASR ctc_lo 列块流水、opset 18 第六批、N150 最新预览/Python 对比/go-no-go）

### TTS 第六阶段：1×1 conv 接入 tap（已落地）

- `K=1/stride=1/pad=0/outL==L/group=1` 且 `SIMDEnabled() && TiledGEMMEnabled()` 的 float32 dense conv1d 走 `conv1dF32K1TapGemm`（`conv1dK1TapEnabled` 默认 true）：直接使用输入 `[C,L]`，无 im2col、无 B panel、无权重打包；`L%8!=0` 仅在 worker 私有 scratch 中补零到 8 的倍数再裁回；无新增公开 `KernelConfig` 字段。
- 行尾统一 4/2/1 行（4x16/4x8/4x4、2x16/2x8/2x4、1x16/1x8/1x4）；4 列 128-bit 窄尾由 `conv1dTapNarrowTailsEnabled` 控制，**默认 false**（本机略慢约 4%；N150 可构建前置 true 做 A/B）；并行阈值改为包内变量 `conv1dParallelMinWork=500000`。**6x16 试验本机慢约 9%，已移除；2x32 / 4x32 试验未采用。**
- 本机串行最新（与 ORT 零噪声）：v00 `你好世界。` **默认 3.53–3.76s / SIMD 564–584ms，min 564 / 中位约 576**（上阶段 541–585ms，噪声内持平；maxAbs 默认 8.77e-6 / SIMD **3.6992e-6**）；`。` **SIMD 186.5–196.4ms，min 186.5 / 中位 192.4**（上阶段 200–221ms，约 −5～7%；maxAbs **7.74e-8**；默认未单列，阶段六默认 1.01–1.15s 供参考）；`a。` **SIMD 187.3–215.2ms、默认 1.227–1.247s**（maxAbs **7.31e-8**）。
- 相对最初：v00 SIMD 47.3s→0.56s 约 **84x**，短句 11.7s→0.19s 约 **61x**；相对阶段六：v00 噪声内持平（**本机未再提升**），短句约 −5～7%。当前热点：`conv1dTap4x16F32` 66.45% flat / 81.58% cum、`StoreSlice` 11.18%、Broadcast 4.61%、addBias 3.29%、Pad 1.32%、Load 1.32%、4x8 0.66%、microKernel 0.66%、ConvTranspose ~1.3%；平均 2.70 核（N150 2.74，几乎一致）。剩余方向：5x16（10 累加器+2B+1A）、K=1 无内层循环专用内核、非 conv（ConvTranspose/pad/binary）与低 OC 层列块并行；**N150 仍有约 1.7x 实时差距**。

### ASR 第四阶段：`ctc_lo` 列块流水打包 + 1 行尾部 SIMD（已落地）

- `ctc_lo` 等大 B（>1MB）按列块流水打包：每块 ≤512KB，缓冲来自 `sync.Pool` 复用，**不分配 12.8MB**；每块打包一次、所有行组任务复用；普通层整块打包上限 4MB→**1MB**；完整 16 列面板走 SIMD，末尾 0–15 列（`ctc_lo` 15 列）纯 Go 补齐。
- 尾部 1/2/3 行改用 1 行 SIMD 内核 `matmulIntegerSIMD1Uint8`（`m<4` 仍纯 Go）；`binaryOp`/Cast 分配优化**未改**（上限约 3–5%，风险/收益不划算）；int8 signed 仍纯 Go。
- 本机 clean SIMD：2s **0.319/0.336s**（RTF 0.160/0.168）、13.6s **1.679s**（RTF≈0.123）、13.6s 分段 **1.825s / 2.687GB**；默认 2s 0.604/0.636s、13.6s 3.616s；文本 `开饭时间`/66 rune 逐字一致；VmHWM after_13s **3,225,300kB**（≤阶段六）、after_2s **1,400,900kB**、after_load **967,196kB**；TotalAlloc 同量级；相对阶段六 SIMD 再降 8–12%。
- profile：`matmulIntegerSIMD4Uint8` **53.9% flat / 58.4% cum**（已含 `ctc_lo`）；尾部/纯 Go 4 行已从 top 消失；剩余 int8 signed SIMD 未实现、binary/DynamicQuantize 各约 5%；**建议 ASR 到此收尾**。默认+SIMD `stt/sensevoice`、`stt/vad`、`internal/ops`、race 全部通过（共享树与干净快照，ASR agent 报告；详见 `stt/sensevoice/PERF.md`，本次未改）。

### opset 18 第六批（已落地）

- `Resize` **`half_pixel_symmetric`**（Resize-19）：v18 及更早显式版本报错，analysis 为版本冲突；与 stretch / keep_aspect_ratio / scales / axes / nearest / linear / cubic / antialias / exclude_outside / tf_crop 组合，数值对齐 ORT/Reference；`half_pixel_symmetric` 不再产生 warning；测试 `TestResizeHalfPixelSymmetricOpset19`（`resize18_test.go`）。
- `BitwiseAnd` / `BitwiseOr` / `BitwiseXor` / `BitwiseNot`：扩展全部 8 个整型（int8/int16/int32/int64/uint8/uint16/uint32/uint64）；浮点类型报错、操作数类型不匹配明确报错；**Bitwise 广播仍未实现、`BitShift` 仍仅 uint8**；测试 `bitwise_types_test.go`（`TestBitwiseTypeMatrix`）、analysis 版本冲突测试。
- 剩余：Resize nearest tie、Cast f16/bf16/uint16 等、Scatter/GroupNorm、ConvTranspose auto_pad/output_shape、Bitwise 广播、BitShift 非 uint8、版本化注册/矩阵等。

### N150 第七阶段最新预览、与现网 Python 对比、go/no-go

- **最新预览**（非生产，已结束）：最新 `wyoming-bridge-simd` SHA `1b49cb35…2fac51`（同轮默认 `23c6f05e…5607`，本轮未单独实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口关闭。结果：TTS `。` **0.506s**、v00 **1.753s**（1.022s 音频，**RTF≈1.72**，仍约 1.7x 实时；上一版 1.915s，约 −8.5%）、流式 **1.855s**（上一版 2.314s）；ASR 2s **0.979s**（RTF 0.490）、13.6s **6.141s**（0.452）、42s **20.563s**（0.490），2s/13.6s/42s 文本全匹配（42s 3× 标准文案逐字一致），FAILURES 0；峰值 RSS：TTS v00 后 1.996GB、流式后 2.402GB、13.6s 后 3.122GB、42s 后 **3.412GB**；无 OOM；生产 HTTP 200/服务 active。
- **与现网 Python 对比（同一模型，已核实）**：Python `melo-tts-api` 的 `MODEL_DIR=/opt/light-tts/models/vits-melo-tts-zh_en` 加载同一 `model.onnx`（sha256 `bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d`，与 Go 本地 `tts-model` 相同）；Python 用 sherpa-onnx C++/ORT（`MELO_THREADS=4`），Go 用纯 Go ONNX + Go FST/lexicon；**不是不同模型**。N150 Python TTS `。` **0.179s**、v00 **0.696s（RTF≈0.68）**；Go 最新 0.506/1.753s 约慢 **2.8x/2.5x**。Python ASR：2s 首次 **2.834s**（含懒加载；`开放时间`）、13.6s **1.429s**、42s **4.729s**（RTF≈0.11）；Go int8 ONNX 与 Python FunASR（PyTorch）同模型家族但精度/运行时不同，Go 2s **0.979s**（`开饭时间`）、13.6s **6.141s**、42s **20.563s**。**结论：当前 Python 生产版 TTS/ASR 均比纯 Go 快；纯 Go 功能已完整但 TTS 未实时、ASR 慢于 FunASR；ASR 切前须语料回归。**
- **并发/默认/混合（上一版二进制 `2c1af85b…` / `4d9e754c…`，非最新；最新未重复）**：SIMD 并发 2 TTS+2 ASR（TTS 短 1.026s、v00 stream 4.047s、ASR 2s 4.473/2.301s，墙钟 4.476s，VmHWM 2.3947GB，avail 4.5703GB）；42s ASR+短 TTS（18.654s/0.906s，HWM 3.0447GB，avail 3.9288GB）；默认构建（TTS 短 2.144s、v00 8.231s、ASR 2s 1.534s、42s 33.260s，HWM 3.4059GB，avail 3.6177GB）；混合 go TTS+http ASR（TTS 0.644s/ASR 0.551s，`开放时间`）、http TTS+go ASR（TTS 0.200s/ASR 1.925s，`开饭时间`）；均无 OOM/协议 bug；详细在 deploy §5.1 与 `$LOCAL_WORK/n150-concurrency-phase6.md`。更早 `8d7e…`/`0c5a…` 为历史。
- **go/no-go 建议（tts-analysis）**：**不整体切双 go；ASR 有条件 go（建议先混合 `-tts-backend=http -asr-backend=go`；前提：生产语料 CER/WER/关键词回归、保留 FunASR 与回滚、VAD/≤10s、MemoryHigh/MemoryMax、切换/回滚演练、多路 42s/高并发验证）；TTS no-go（保留现网 Python，等 RTF≈1.0 以内再评估）。** 回滚触发条件：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续 <1GB、settings 被修改。**当前未切生产、未做生产切换/回滚演练。**

### 测试与文档（第七阶段）

- 默认+SIMD 全量 `go test ./...` 均 exit 0（本轮实测；STT 默认约 26.15s / SIMD 约 8.51s）；`go vet ./...`、`go build ./...`、`git diff --check` 通过；`stt/sensevoice`/`stt/vad`/`internal/ops`/race 在默认+SIMD 通过（ASR agent 报告，见 PERF.md）。
- 文档同步：`README.md`（TTS 第六阶段/tap K1、ASR 第四阶段、opset 第六批、N150 第七阶段、Python 对比、并发/默认/混合标注、go/no-go、测试）；`tts/melotts/README.md`（性能表/K1 tap/热点/N150/Python 对比）；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`（tap K1、ASR ctc_lo 列块/1 行尾部、新数值、未采用实验、go/no-go）；`Operators.md`（Resize `half_pixel_symmetric`、Bitwise 8 整型、MatMulInteger 第四阶段；统计 198/✅165/❌33/Test ✅124 不变）；`cmd/wyoming-bridge/deploy/README.md`（§5.1 最新预览、上一版并发、Python 对比、§6/§7/§8）；本 CHANGELOG。旧阶段数值保留为历史并标注；本轮未改源码/其它包 README（`stt/sensevoice/README.md`、`PERF.md` 由 ASR agent 更新）；未 commit。

## 2026-12-24（第六阶段收尾：TTS tap 融合 conv1d、ASR uint8 SIMD、N150 新预览/并发混合、opset 18 第五批）

### TTS 第五阶段：tap 融合 conv1d（已落地）

- 对 float32、stride=1、group=1 dense Conv1d：不再 im2col、不复制 B panel；对输入做一次零 padding 后用融合 tap 微内核（4x16/4x8/1x16/1x8）按 (ic,k) 累加；权重保持原 `[OC][C][K]` 直接读取（无需重排/持久缓存）；每个 C 输出块只 load/store 一次；K=3 展开；`outL` 向上补到 8 的倍数写 worker 私有 scratch 再裁回；按 4 行组并行；门控 `kc.SIMDEnabled() && kc.TiledGEMMEnabled()`，其余走旧 col+GEMM 回退；无新增公开 `KernelConfig` 字段；输入 scratch 复用、TTS 最大额外几 MB。旧的 im2col 直写 packed B 实验（收益不稳定）与 strided tap 路径（短句更慢）已移除。
- 本机串行最新（与 ORT 零噪声）：v00 `你好世界。` **默认 3.82–4.00s / SIMD 541ms min · 560ms 中位**（单次日志 584.97ms；maxAbs 默认 8.77e-6 / SIMD 3.81e-6）；`。` **默认 1.01–1.15s / SIMD 200ms min · 217ms 中位**（单次 203.17ms；maxAbs 约 9.88e-8）；`a。` **默认 1.09–1.37s / SIMD 202ms min · 205ms 中位**（maxAbs 约 1.14e-7）。
- 相对上一阶段 SIMD（0.750 / 0.273 / 0.279s）约 1.36–1.39x；相对最初 v00 47.3s → 0.54s（SIMD 约 **87x**）、短句 11.7s → 0.20s（约 **58x**）；本机 v00 RTF≈0.53（1.022s 音频）。阶段五及更早数值保留为阶段记录。
- 当前热点（SIMD profile）：`conv1dTap4x16F32` 61% flat / 78% cum、`StoreSlice` 10.3%、Broadcast 6.85%、Load 3.4%、通用 microKernel 2.7%、ConvTranspose col2im 2.05%、Pad 2.05%、binary SIMD 3.4%、futex 2.7%；memmove 已不在前 18。剩余方向：1x1 conv 接入 tap、融合内核 2x32/预取/K 展开、ConvTranspose/Pad；N150 仍约 1.9x 实时。

### ASR 第三阶段：uint8 AVX2 SIMD MatMulInteger + 纯 Go 小 M 列切块（已落地）

- 新增 `internal/ops/matmul_integer_simd_amd64.go`（build tag `goexperiment.simd && amd64`）：uint8 AVX2 256-bit，4 行×16 列；`Uint16x16.Mul` + 2×`Uint32x8` 累加；B panel 打包 + `sync.Pool`（≤4MB）；`ctc_lo` 12.8MB 跳过打包；int8 signed 仍走纯 Go；默认/非 SIMD 构建由 `matmul_integer_simd_fallback.go` 返回 false 走纯 Go。纯 Go 小 M 列切块（默认构建也生效，2s M=37 减少尾延迟）；未改 fp32 GEMM/conv。
- 本机 clean（int8）：SIMD 2s **0.354/0.364s**（RTF≈0.18）、13.6s 整段 **1.911s**（RTF≈0.14）、13.6s 分段 **2.073s（RTF≈0.152）/ 2.68GB**；默认 2s 0.605/0.612s、13.6s 3.437s（分段 3.726s）；文本 `开饭时间` / 66 rune 逐字一致；VmHWM after_13s 3,227,404kB（+0.07% 噪声）；全量 `stt/sensevoice`、`stt/vad`、`internal/ops`、race 在默认与 SIMD 均通过（ASR agent 报告；`stt/sensevoice/PERF.md`、README 已由 ASR agent 更新，本次未改）。
- 剩余瓶颈：`matmulIntegerSIMD4Uint8` 45.8% flat / 49.1% cum；`ctc_lo` 跳过 SIMD 约 12%；尾部 3 行纯 Go；binary/DynamicQuantize 各约 4.8%。

### opset 18 第五批（已落地；Cast 已修正为 ONNX/ORT 语义）

- `Resize`：`tf_crop_and_resize` + `roi`（v11+；v10 报错；roi f32/f64；`extrapolation_value`；与 axes/keep_aspect_ratio_policy/antialias/exclude_outside 等组合，常规组合数值对齐 ORT；越界按 ONNX 参考，测试注释记录 ORT 对部分 extrapolation 组合有差异）；`half_pixel_symmetric` 仍未实现（显式报错 + warning）。
- `Pad`：`constant_value` 支持 f32/f64/int32/int64/uint8/int8 并保持 dtype（int64 大值/float64 精度不丢）；支持 `axes` + `constant_value` 组合；测试 `pad_constant_test.go`。
- **`Cast`（lead 修正）**：int→int 按 ONNX/ORT 截断回绕（v13/v18/v19 均如此，`saturate` 不影响 int→int）；**float→int8/uint8 保留项目既有 saturate 夹取**（与 ORT 的 float→int 回绕不同；作为已记录的项目约定/偏差写入 `docs/MODEL_SPECIALIZATIONS.zh-CN.md`，目标模型不受影响）；`TestCastIntegerWrapsAndFloatSaturates`（`cast_saturate_test.go`）已更新；Cast 修正后 `internal/ops` 默认+SIMD 复测通过。
- 测试：`resize18_test.go`、`pad_constant_test.go`、`cast_saturate_test.go` 等；剩余：half_pixel_symmetric、nearest tie、Cast f16/bf16/uint16 等、Scatter/Bitwise/GroupNorm、ConvTranspose auto_pad/output_shape、版本化注册/矩阵等。

### N150 新二进制完整 Wyoming 预览 + 上一版就绪/并发/默认/混合验证

- **新预览**（非生产，已结束）：新 `wyoming-bridge-simd` SHA `2c1af85b…d7142`（同轮默认 `4d9e754c…0523`，本轮未单独实测）；`GOMEMLIMIT=3GiB GOMAXPROCS=4`、11300/17860 + 独立 settings；现网 10300/7860、三服务、settings 未动；预览停止、端口释放。结果：TTS 短句 **0.522s**、v00 **1.915s**、流式输入 **2.314s**（22 chunks/90112B，`synthesize-stopped` 正常）；ASR 2s **1.068s（RTF 0.534）**、13.6s **6.757s（RTF 0.497）**、42s **21.103s（RTF 0.502）**，文本全匹配（42s 3× 标准文案逐字一致），FAILURES 0；峰值 RSS：TTS v00 后 1.992GB、流式后 2.387GB、13.6s 后 3.120GB、42s 后 **3.409GB**；无 OOM；停止后生产 HTTP 200 / 服务 active。
- **结论**：ASR 在 N150 已实时（RTF≈0.50）；**TTS v00 1.915s / 1.022s 音频（RTF≈1.87），仍约 1.9x 实时**，短句 0.522s；TTS 仍是切生产主要门槛。相对本机 N150 慢约 **2.6–3.5x**（TTS v00 0.54→1.915 ~3.5x、短句 0.20→0.522 ~2.6x、ASR 2s 0.354→1.068 ~3.0x、13.6s 1.911→6.757 ~3.5x；与之前 2.4–2.6x 不同，因本机 tap/SIMD 收益更大，如实记录）。生产仍 HTTP、未切。
- **上一版二进制的就绪/并发/默认/混合测试**（非生产、已清理；SIMD `8d7ec91d…9132a` / default `0c5af709…c1775c`，**非本轮新二进制**）：SIMD 并发 2 TTS+2 ASR（TTS 短 1.314s、v00 stream 5.281s、ASR 2s 5.652/2.639s，墙钟 5.657s，VmHWM 2.397GB，最低 avail 5.38GB）；42s ASR+短 TTS（27.721s/1.088s，HWM 3.036GB，最低 avail 4.74GB）；默认无 SIMD（TTS 短 2.056s / v00 8.556s、ASR 2s 1.584s，HWM 2.394GB）；混合 go TTS+http ASR（TTS 短 0.661–0.680s、ASR 2s 0.354–1.397s；FunASR 文本 `开放时间`）与 http TTS+go ASR（TTS 0.795s、ASR 2s 2.371s）；无 OOM/重启/协议 bug。**纯 Go int8 与现网 FunASR 对同一 2s 样本文本不同（`开饭时间` vs `开放时间`，非协议 bug），切 ASR 前需生产语料回归**；本轮新二进制未重复并发/默认/混合；详见 `cmd/wyoming-bridge/deploy/README.md` §5.1。

### PGO 试验（已试，未采用）

- Go 1.26.8 `-pgo`，用 TTS v00 + ASR 13.6s CPU profile 合并；同一 SIMD harness 交替：TTS v00 普通 0.49–0.59s vs PGO 0.51–0.61s；ASR 13.6s 普通 1.68–1.85s vs PGO 1.78–1.88s。无稳定收益（热点为手写 `archsimd` 微内核，PGO 主要优化 Go 控制流/内联）；**不加入默认构建**；profile 不提交（harness 可保留在 work）。已记录到 README/本 CHANGELOG/MODEL_SPECIALIZATIONS。

### 测试与文档

- 默认全量 `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=... go test -count=1 ./...` 均 exit 0（本轮实测；STT 默认约 25.6s / SIMD 约 9.0s；Cast 修正后 `internal/ops` 默认+SIMD 已复测通过）；`go vet ./...`、`go build ./...`、`git diff --check` 通过。
- 新增/更新测试：`conv1d_tap_fastpath_test.go`、`pad_constant_test.go`、`cast_saturate_test.go`、`matmul_integer_test.go`（`TestMatMulIntegerSmallMTiledAndSIMD`、`TestMatMulIntegerTiledSIMDConfigParallel`）、`resize18_test.go` 等；`conv1d_tap` 与 `matmul_integer` SIMD 详见 `README.md` 测试表。
- 文档：`README.md`（TTS/ASR 最新数值与优化、tap、ASR SIMD、opset 第五批、N150 新预览与上一版就绪/并发/混合、文本差异风险、PGO、测试）；`Operators.md`（Resize/Pad/Cast/MatMulInteger，统计不变）；`tts/melotts/README.md`（性能表/优化/热点/N150 新值）；`docs/MODEL_SPECIALIZATIONS.zh-CN.md`（tap、ASR uint8 SIMD/小 M、Cast float→int8 saturate 约定、PGO 未采用、移除 packed-B/strided tap、新数值）；`cmd/wyoming-bridge/deploy/README.md`（§5 参考、§5.1 新预览 + 上一版并发/默认/混合标注、§6/§7/§8）；本 CHANGELOG。本轮未改源码/其它包 README（`stt/sensevoice/PERF.md`、`stt/sensevoice/README.md` 由 ASR agent 更新）；未 commit。

## 2026-12-24（补充：目标模型 / 硬件特化与调参清单）

### 新增文档

- 新增 `docs/MODEL_SPECIALIZATIONS.zh-CN.md`（中文），登记本 fork 中针对目标模型（MeloTTS / SenseVoice）与目标硬件（本机开发机 / N150）的特化、调参与模型适配。
- **原则**：通用运行时默认保持通用 ONNX 算子语义；允许必要的目标模型/硬件特化与调参，但每项须记录位置、触发条件、是否默认启用、回退、语义/精度影响与验证证据；新增/修改特化须同步更新清单与 CHANGELOG；禁止在通用运行时按模型名/层名硬编码（当前核查未发现此类运行时分支；注释中的模型名仅作动机说明；`node.Name` 仅用于报错/profile/可视化/通用作用域名）。
- **通用运行时调参**（触发条件通用，数值按 MeloTTS/SenseVoice/N150 调）：4×16 AVX2+FMA GEMM 微内核（4×8/8×8/4×24 对比；本机约 +25%）；B panel packing 阈值（SIMD tiled `M>=128`，标量 tiled `M>=8`）；conv1d im2col+GEMM 与 K=1 直接输入特化；depthwise conv1d 直接内核（`UseDepthwiseKernel`）；ConvTranspose1d GEMM+col2im（`UseConvTransposeGEMM`）；MatMulInteger 快速路径（int32 累加、4 行共享 B、4 路展开、4 行任务组并行、阈值 `1<<20` MAC）；Where 标量/广播快速路径；Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue SIMD；KernelConfig 默认值与可调项（`UseSIMD` / `UseTiledGEMM` / `UseParallelOps` / `UseParallelConv` / `MaxThreads` 等）。说明调参在本机（AMD Zen5，4 vCPU）与部分 N150 预览上选出，换模型/硬件需复测；正确性不依赖模型名。
- **模型适配包**：`tts/melotts`（NFC、FST 顺序、lexicon/PhraseMatcher、OOV、AddBlank、44100 Hz、`add_blank=1`、`n_speakers=1`/sid=1、noise 0.667/0.8、length_scale 1.0、speed 覆盖、silence_scale 0.2、`ScaleSilence` float32 截断、句级流式、已知复刻行为/怪癖、`With*`/`WithSynth*` 覆盖）；`stt/sensevoice`（16k mono、Kaldi fbank 80、LFR(7,6)、CMVN 560、logits `[1,T+4,25055]`、跳过前 4 个 query 字段、CTC、`Language=auto`、`ITN=false`（`text_norm=15`）/`ITN=true`（14）、`▁`→空格、fp32/int8 及 int8 精度退化示例、metadata 解析、`Options.Threads`/GOMAXPROCS）；`stt/vad`（Silero VAD v5 16k/512+64/state/标量 `sr` 规避、默认阈值/10s/merge/pad/MinSegment、能量回退、外部 2.2MB 模型、`-vad=false`）；`cmd/voice-api` 与 `cmd/wyoming-bridge`（N150 默认模型目录、OpenAI/Wyoming 适配、go/http 切换、N150 go/preview service 显式 `-asr-model=int8`（CLI 默认 auto/sensevoice）、VAD 默认开/10s、非 WAV/44.1k/立体声仍走 ffmpeg；部署配置特化而非内核；生产仍 HTTP、未切）。
- **未合入/实验**：`/sdp` 分支零乘剪枝（约 2424/10680 节点，离线输出一致，SIMD 收益在噪声内、默认约 5%，**未合入运行时**；如未来合入须显式可选、默认关闭并登记）；已放弃的 8×8/4×24 微内核（通用性能实验）；README 中列为“下一步”的数据搬运/im2col 直写 B panel/预打包权重等性能 WIP 不列入已落地。
- **验证/维护**：记录默认 + SIMD 全量测试（STT 默认约 25.8s / SIMD 约 10.5s）、ORT maxAbs、N150 预览数据及引用（README/PERF/deploy）；新增特化须更新清单 + CHANGELOG；每季度或重大优化后复核调参有效性；仅描述已落地/已存在内容。
- `README.md` 新增“目标模型 / 硬件特化与调参记录”简短章节与链接，并在“中文文档约定”加入该文档链接。本次仅改文档，不改源码、其它 README 或部署 README，不 commit。

## 2026-12-24（第五阶段收尾：TTS/ASR 性能优化、opset 18 第四批、N150 再次预览）

### TTS 最新性能与优化

- 新优化：**4×16 AVX2+FMA GEMM 微内核**（由 4×8 → 4×16，微基准约 +25%；8×8 / 4×24 实测更慢已放弃）；B panel packing 阈值 `M>=128`；Add/Sub/Mul/Div 与 LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退；与标量逐位一致）。
- 本机串行最新（与 ORT 零噪声）：v00 `你好世界。` **默认 3.745s / SIMD 0.750s**（maxAbs 8.77e-6 / 1.09e-5；45056 样本）；`。` **默认 1.158s / SIMD 0.273s**（maxAbs 约 7.5e-8 / 1.0e-7）；`a。` **默认 1.272s / SIMD 0.279s**。
- 相对最初：v00 SIMD 47.3s → 0.750s（约 **63x**）；短句 11.7s → 0.273s（约 **43x**）。旧 3.81s / 0.977s 保留为阶段二记录。
- 剩余热点（profile）：4×16 微内核 40%、`LoadFloat32x8Slice` 23.6%、im2col1d memmove 10.9%、`StoreSlice` 7.9%、Broadcast 4.2%；下一步是数据搬运/im2col 直写 B panel/预打包权重，不是继续扩算子。
- `tts/melotts/README.md` 性能表已更新为当前值（保留优化前/阶段一/阶段二记录）。

### ASR 最新性能与优化

- `MatMulInteger`：int32 累加、去掉逐元素减 bZP、4 行共享 B、4 路展开、按 4 行任务组并行（KernelConfig 尊重 `UseParallelOps` / `MaxThreads`）；`Where` 增加标量/广播快速路径（里程表增量索引，替代逐元素 3 次 `BroadcastIndex`）。
- 本机 int8：2s 稳态 **0.617s**（RTF≈0.31；原 2.06s）；13.6s 整段 **3.578s**（RTF≈0.26；原 13.35–13.96s，约 3.7–3.9x）；13.6s 分段 **3.703s / 2.68GB**；文本逐字一致、内存持平；2s 烟测 `开饭时间`。
- 剩余瓶颈：MatMulInteger 仍约 64–72% CPU；float32 attention GEMM 约 13%（本轮 SIMD 微内核会进一步改善）；小 M 分块、8 行/打包可再优化。
- `stt/sensevoice/PERF.md` 与包 README 已由 ASR 工作更新，本条目不重复其全文。

### opset 18 第四批（已落地）

- `Resize`：`exclude_outside=1`（v11+；与 axes / antialias / keep_aspect_ratio_policy / coordinate modes 组合，数值对齐 ORT；v10 忽略）。
- `Split`：`num_outputs > axis size` 按 ONNX reference 处理（末尾 0 块；v17 旧路径不变）+ analysis `inferSplit` 输出形状校验。
- `LayerNormalization`：f64 输入（单/多输出；`Mean` / `InvStdDev` 的 `stash_type=1` 输出为 float32；`stash_type!=1` 多输出仍报错）。
- 测试：`internal/ops/resize18_test.go`、`internal/ops/split_cast_p1_test.go`、`internal/ops/layernorm_f64_test.go`、`internal/analysis/split_inference_test.go`。
- 剩余：Resize `tf_crop_and_resize` / `half_pixel_symmetric` / nearest tie 规则、Cast int 源饱和与 f16/bf16 等、Pad int/bool constant、版本化注册/矩阵、Scatter/Bitwise/GroupNorm、ConvTranspose `auto_pad` / `output_shape` 等。

### N150 再次预览（新二进制，非生产）

- 新 `wyoming-bridge-simd`（SHA `8d7ec91d…9132a`）重跑同一完整 Wyoming 全链路脚本；预览 11300/17860 + 独立 settings、`GOMEMLIMIT=3GiB GOMAXPROCS=4`；现网 10300/7860、三服务、settings 全程未动；预览已停止、端口已释放；**未切生产**。
- 实测：TTS `。` **0.565s**、v00 **1.980s**、流式输入 **1.920s**；ASR 2s **1.399s**（RTF 0.700）、13.6s **8.836s**（RTF 0.650）、42s **28.665s**（RTF 0.683）；2s/13.6s/42s 文本分别全匹配（42s 3× 标准文案逐字一致），无 FAILURES；峰值 RSS：TTS 后 2.22GB、流式后 2.38GB、13.6s 后 3.12GB、42s 后 **3.41GB**；无 OOM；停止后生产 available≈7.8GB。
- 相对本机 N150 慢约 **2.1–2.6x**：TTS v00 0.750→1.980s、短句 0.273→0.565s、ASR 2s 0.617→1.399s、13.6s 3.578→8.836s。
- **结论：ASR 在 N150 已达到实时（RTF 0.65–0.70）；TTS v00 约 1.98s / 1.02s 音频（RTF≈1.94），仍约 1.9x 实时；生产仍为 HTTP 后端，未切生产。** TTS 仍是切生产的主要门槛；ASR 已实时。
- 未验证：默认二进制 N150 实测、生产切换/回滚演练、并发压力、完整单二进制非 WAV 上传。
- 完整 Wyoming 逐事件结果与同步记录见 `cmd/wyoming-bridge/deploy/README.md` §5.1。

### 测试与验证

- 默认全量 `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...` 与 `GOEXPERIMENT=simd MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...` 均 exit 0（本轮实测；STT 默认约 25.8s / SIMD 约 10.5s）。
- `go vet ./...`、`go build ./...`、`git diff --check` 通过。
- 新增/更新测试：`internal/ops/gemm_simd_avx2_16_test.go`、`activation_simd_amd64_test.go`、`activation_simd_dispatch_test.go`、`binary_simd_dispatch_test.go`、`where_fast_test.go`、`layernorm_f64_test.go`、`resize18_test.go`、`split_cast_p1_test.go`、`internal/analysis/split_inference_test.go` 等。

### 文档

- `README.md`：更新 TTS 当前性能/阶段记录/剩余热点、ASR 最新性能与优化、opset 18 第四批、N150 再次预览表与结论、风险/剩余/测试段；明确 ASR 实时、TTS 仍约 1.9x 实时、未切生产、不替代线上。
- `Operators.md`：更新 Resize、Split、LayerNormalization、MatMulInteger、Where 备注；统计数字不变。
- `tts/melotts/README.md`：性能表与性能现状更新为当前值（保留阶段记录）。
- `cmd/wyoming-bridge/deploy/README.md`：更新 §5 本机参考、§5.1 N150 再次预览（保留完整 Wyoming 逐事件结果）、§7 风险与 §8 检查清单。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

## 2026-12-24（第四阶段：N150 非生产预览实测）

### 预览环境与执行结果

- N150 非生产预览使用 SIMD 二进制 `wyoming-bridge-simd`、双 go 后端、int8 ASR、Silero VAD；备用端口 **11300/17860**、独立预览 settings、`GOMEMLIMIT=2GiB GOMAXPROCS=4`。
- 现网 10300/7860、生产 unit/settings 与 Python 服务保持运行未动；预览进程已停止、11300/17860 已释放；新目录 `/opt/asr-go/models/sensevoice` 与 `/opt/light-tts/wyoming-bridge-purego` 已上传并校验，生产旧目录未覆盖；**未切生产**。

### 实测结果（N150，非生产预览）

- UI `/`：200 / 53020B。
- TTS `/api/tts` `。`（默认 `silence_scale=0.2`）：**0.691s**（2252 帧 / 4548B）。
- TTS `/api/tts` v00 `你好世界。`：**2.493s**（45056 帧 / 90156B）。
- TTS `/api/tts/stream` `。`：**0.687s**（4504B raw PCM，44100/16-bit/mono）。
- ASR 2s（int8）：**5.035s** → `开饭时间`。
- ASR 13.6s（VAD 分段，int8）：**33.927s**，文本与预期标准文案逐字一致。
- Wyoming `describe`：返回 `info`（version 1.12.0）。
- 峰值 RSS：短句/2s 约 **2.03GB**；13.6s 后约 **2.67GiB**（2,796,608 kB）；无 OOM。停止后生产 HTTP 200、服务 active、内存 available 约 6.9GB。
- 相对本机（4 vCPU 开发机），N150 慢约 **2–2.5x**：SIMD TTS v00 0.977s → 2.493s，短句 0.346s → 0.691s，ASR 2s 约 2.06s → 5.035s，13.6s 13.96s → 33.927s。

### 结论与未验证

- **结论：N150 上 TTS/ASR 仍约 2.4–2.5x 实时，未达到实时替代现网门槛，暂不切生产**；可继续用于预览/离线/异步验证。
- 未验证：N150 42s 长音频、完整 Wyoming 音频事件（逐事件合成/识别）、生产切换/回滚演练、默认二进制 N150 实测；`cmd/voice-api` 未在 N150 部署/验证。
- 下一步：性能 / 42s N150 长音频 / 完整 Wyoming 音频事件 / 生产切换决策；仅在验收通过后才考虑生产切换。
- `cmd/wyoming-bridge/deploy/README.md` 已由 lead 同步预览结果与部署说明；本条目与 [README.md](../README.md) 的“N150 非生产预览实测”一致。

### 文档

- `README.md`：新增“N150 非生产预览实测”小节（环境、实测表、相对本机对比、结论、未验证项），更新当前进展、尚未完成项、风险与测试/部署说明。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

## 2026-12-24（第三阶段收尾：TTS 性能、ASR VAD/长音频、opset 18 第三批、N150 部署准备）

### TTS 最新性能（替换阶段一当前值；旧值为阶段记录）

- 新优化：`ConvTranspose1d` 改用 GEMM + col2im（支持 stride / dilation / 正负 pad / `output_padding` / `output_shape` / group / bias；`UseConvTransposeGEMM` 门控，关闭回退标量散射）；depthwise conv1d 增加直接内核（`UseDepthwiseKernel` 门控，失败/关闭回退 im2col+GEMM）。
- 实测（本机 4 vCPU，与 ORT 零噪声）：
  - v00 `你好世界。`：优化前 47.4s → 阶段一默认 5.29s / SIMD 2.44s → 当前默认 **3.81s** / SIMD **0.977s**（45056 样本；maxAbs 8.77e-6 / 1.09e-5）。
  - `。`：11.7s → 1.50s / 0.70s → 当前 **1.14s** / **0.346s**（maxAbs 约 7.5e-8 / 1.0e-7）。
  - `a。`：13.8s → 1.61s / 0.79s → 当前 **1.24s** / **0.346s**。
  - 相对最初默认，v00 当前默认约 **12.4x**、SIMD 约 **48x**。
- 本机 SIMD v00 约 0.977s / 1.02s 音频（RTF≈0.96，接近实时）；默认构建约 3.7x 音频时长。**N150 未实测，仍不能宣称可替代线上。**
- 剩余热点（SIMD profile）：GEMM 微内核约 43%、memmove 约 13%、`BroadcastFloat32x8` 约 11%、StoreSlice 约 6.4%、elementwise/Pad 约 5–8%；FusedConv epilogue 很小，LayerNorm/Softmax 占比小。下一步是微内核/数据布局与 elementwise，而不是继续扩算子。
- `tts/melotts/README.md` 性能表已更新为当前值（保留阶段一与优化前数据）。

### ASR VAD / 长音频（已落地）

- 新增 `stt/vad`：纯 Go Silero VAD v5（2.2 MB 模型；每帧概率与 ORT 一致）+ 能量/自适应 RMS 回退；默认 `MaxSegmentSeconds=10`、阈值 0.5、merge gap 1.0s、pad 0.25s；短音频 ≤10 s 原样单段、不跑 VAD；`Disabled` / `-vad=false` 可关；长静音跳过；无 overlap。
- `stt/sensevoice` 新增长音频 API：`NewLongTranscriber`、`LongTranscriber.Transcribe` / `TranscribeInt16`、`LongResult{Result, Segments, Segmented}`；短音频/关闭分段结果与直接 `Transcribe` 完全一致；长文本智能拼接、`Tokens` 顺序拼接、时间戳为段起点 + 段内偏移（边界精度约 60 ms）；纯静音返回空文本。
- `cmd/voice-api`：`-vad`（默认 true）、`-vad-model`、`-vad-max-seconds`（默认 10，范围 2–15 校验）；自动发现 `<sensevoice-dir>/vad` 或父目录；显式 VAD 路径不存在启动报错；找不到则能量回退。
- `cmd/wyoming-bridge`：`-asr-vad`（默认 true）、`-vad-model`、`-vad-max-seconds`（默认 10）；go ASR 走 `LongTranscriber`；显式 VAD 路径不存在默认回退能量并记日志；HTTP 默认路径未变。
- 实测（本机串行 int8，`GOMEMLIMIT=3GiB`）：13.6 s 分 2 段 = 13.96 s / 峰值 **2.68 GB**，文本逐字一致；42 s 分 5 段 = **40.87 s** / 峰值 **2.98 GB**（整段 int8 9.78 GB / fp32 9.70 GB；本次未跑 fp32 42 s）；42 s 经 voice-api 40.62 s / 2.96 GB、bridge 40.81 s / 2.98 GB，文本 3× 逐字一致；2 s 行为/测试不变（`开饭时间`，约 1.09 GB）。VAD 模型缺失/失败自动能量回退（13.6 s 回退逐字一致）；Silero 模型不在仓库，需放到 `<sensevoice-dir>/vad/silero_vad.onnx`（MIT，2.2 MB）。
- 已知风险：分段边界可能个别词/空格差异；N150 预计慢 2–3 倍；`sr` shape `[1]` 在本仓库 `Equal`/`If` 行为与 ORT 有差异，本包用标量 `sr` 规避（潜在运行时 bug 待查）；长音频仍依赖 int8 + VAD + 内存限制；未在 N150 实测。`stt/sensevoice/PERF.md` 已由 ASR 工作更新（本条目不重复其全文）。

### opset 18 第三批 P1（已落地）

- `Resize` 18：`axes` 属性、`keep_aspect_ratio_policy`（stretch / not_larger / not_smaller）、`antialias`（linear / cubic）、非 4D 可分离插值、v10/11/17/18 版本边界、对未支持模式显式报错。
- `Split`：`split` 输入校验与 `num_outputs` 互斥。
- `Cast`：新增 `UINT8` 目标、`f64 → int8`、bool 源归一化。
- 测试：`internal/ops/resize18_test.go`、`internal/ops/split_cast_p1_test.go`。
- 剩余：`Resize` `exclude_outside` / `tf_crop_and_resize` / `half_pixel_symmetric`、`Cast` f16/bf16/uint16 等、`LayerNorm` f16/f64、`Split` `num_outputs > axis size`、版本化注册/矩阵等。

### 单二进制 / N150 部署准备

- `cmd/wyoming-bridge` 双 go 后端联合烟测（本机）：TTS `。` 1.48s、流式 1.47s、ASR 2s 2.07s，进程峰值约 2.3GB；二进制 + Web API 约 1.9GB。
- `cmd/wyoming-bridge/deploy/` 新增 N150 预览/切换服务文件（`wyoming-bridge-http.service`、`wyoming-bridge-go-preview.service`、`wyoming-bridge-go.service`）、模型 sha256（`tts-models.sha256`、`asr-models.sha256`）与 `deploy/README.md`；**未在 N150 执行**。
- N150 只读核查事实：Go 1.24.4、8GB（约 6.7GB avail）、根盘 3.5G free、无 SenseVoice ONNX 模型、MeloTTS 模型已有；尚未上传模型/二进制、未部署；`cmd/wyoming-bridge` 默认仍为 HTTP 后端，未改动现有 `$OLD_BRIDGE` 与 N150 环境。下一步是 **N150 预览实测（不切生产）**。

### 验证

- `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...`：全绿（含 `stt/vad`、`cmd/voice-api`、`cmd/wyoming-bridge`、STT 约 38.6s；由 lead 执行）。
- `go vet ./...`、`go build ./...`：本次文档更新时复核通过。
- `git diff --check`：干净。
- `GOEXPERIMENT=simd go test ./internal/ops ./onnx ./tts/melotts`：待维护者随后补跑，本文档更新时尚未记录结果。

### 文档

- `README.md`：更新 TTS 当前性能与剩余热点、SIMD 状态、ASR VAD/长音频、opset 18 第三批、N150 部署准备与测试段；继续明确尚未部署/未替代线上。
- `Operators.md`：更新 Conv、ConvTranspose、Resize、Split、Cast 备注；统计数字不变。
- `tts/melotts/README.md`：性能表更新为当前值（保留阶段一与优化前数据）。
- `docs/CHANGELOG.zh-CN.md`：追加本条目。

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
- **尚未部署 N150**；`cmd/wyoming-bridge` 默认仍为 HTTP 后端，未改动现有 `$OLD_BRIDGE` 与 N150 环境；当前不替代线上 TTS/STT 服务。完整单二进制仍需解决 ffmpeg/非 WAV 上传与性能、VAD/部署。

### 验证

- `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...`：全绿（含 `cmd/voice-api`、`cmd/wyoming-bridge` 回归测试、`stt/sensevoice` 约 40s）。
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

- `MELOTTS_MODEL_DIR=$LOCAL_WORK/tts-model go test -count=1 ./...`：全绿。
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
