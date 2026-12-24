# cmd/wyoming-bridge：单二进制 Wyoming + Web UI + 进程内 MeloTTS/SenseVoice

本目录把原 `$OLD_BRIDGE` 服务整理进 fork，验证“**单个 Go 二进制同时提供
Wyoming + Web UI + 进程内纯 Go TTS/ASR**”的可行性。

- 默认仍是 **HTTP 后端**（FunASR OpenAI / MeloTTS OpenAI），行为与原 bridge 一致，不加载任何模型。
- 可选 `-tts-backend=go` / `-asr-backend=go`：进程内直接调用 fork 的 `tts/melotts`、
  `stt/sensevoice`；不需要 Python、cgo、OpenFST C++。go ASR 默认对长音频做 VAD/能量分段
  （`-asr-vad=true`，单段 ≤10 s；Silero VAD 缺失时能量回退），42 s int8 本机峰值 ~2.98 GB；
  默认 HTTP 后端不受影响、不加载 VAD。
- Web UI 的 `index.html` 通过 `//go:embed web/index.html` 内嵌，**从任意工作目录启动都可访问**；
  Wyoming 与 HTTP UI 由同一个进程监听。
- **生产状态**：N150 生产端口 10300/7860 已切纯 Go SIMD 试运行（MeloTTS + SenseVoice int8 + VAD）；Python 两服务保留回滚。当前为试运行，正式质量/稳定性验收仍在继续；本目录同时保留默认 HTTP 后端的回滚兼容。
- 与 `cmd/voice-api`（OpenAI 兼容 voice-api）互补；本目录只做 bridge 进程内后端。


## 构建与运行

在 fork 根目录执行（Go 1.26+）：

```bash
cd $LOCAL_REPO
go build ./cmd/wyoming-bridge           # 生成当前目录下的 wyoming-bridge
go build -o /tmp/wyoming-bridge ./cmd/wyoming-bridge   # 或指定输出到别处
```

本目录直接使用 fork 根模块，无需 `replace`；依赖仅 fork 内包、`golang.org/x/text`、
`google.golang.org/protobuf`（根 `go.mod` 已声明）。测试：

```bash
go test ./cmd/wyoming-bridge -v -count=1   # 默认轻量，4 个模型 smoke（TTS/ASR/双 go/长音频）自动 Skip
```

### 1) 默认 HTTP 模式（与现网行为一致）

```bash
go run ./cmd/wyoming-bridge \
  -listen 0.0.0.0:10300 -ui-listen 0.0.0.0:7860 \
  -settings-file /var/lib/wyoming-bridge/settings.json \
  -asr-url http://127.0.0.1:8001/v1/audio/transcriptions \
  -tts-url http://127.0.0.1:7861/v1/audio/speech
```

默认参数与原 bridge 相同：`-asr-model`（默认 `sensevoice`）、`-tts-model`（`melotts`）、
`-tts-voice`（`zh_CN`）、`-asr-url`、`-tts-url` 仍原样用于 HTTP 请求；默认不加载模型。

### 2) 只开进程内 TTS（ASR 仍 HTTP）

```bash
go run ./cmd/wyoming-bridge \
  -tts-backend=go -melotts-dir=$LOCAL_WORK/tts-model \
  -asr-backend=http \
  -listen 127.0.0.1:18301 -ui-listen 127.0.0.1:17861 \
  -settings-file /tmp/wb-go-tts.json
```

本机模型目录：`$LOCAL_WORK/tts-model`（含 `model.onnx`、`lexicon.txt`、`tokens.txt`、
`date.fst`/`number.fst`/`phone.fst`/`new_heteronym.fst`）。N150 默认路径是
`/opt/light-tts/models/vits-melo-tts-zh_en`（尚未在本原型中部署/验证）。

### 3) 只开进程内 ASR（TTS 仍 HTTP；优先 int8）

```bash
go run ./cmd/wyoming-bridge \
  -asr-backend=go -asr-model=int8 \
  -sensevoice-dir=$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -tts-backend=http \
  -listen 127.0.0.1:18302 -ui-listen 127.0.0.1:17862 \
  -settings-file /tmp/wb-go-asr.json
```

本机模型目录含 `model.onnx`（895MB）与 `model.int8.onnx`（229MB）；`-asr-model=int8`
显式选 int8。N150 预期目录为 `/opt/asr-go/models/sensevoice`（尚未部署）。

### 4) 同时启用两个进程内后端

```bash
GOMEMLIMIT=2GiB go run ./cmd/wyoming-bridge \
  -tts-backend=go -asr-backend=go -asr-model=int8 \
  -melotts-dir=$LOCAL_WORK/tts-model \
  -sensevoice-dir=$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -listen 127.0.0.1:18300 -ui-listen 127.0.0.1:17860 \
  -settings-file /tmp/wb-go-both.json
```

**两后端同时启用会在启动时同时加载两个模型**（见“内存/性能”），8GB 机器请谨慎；验证时建议
一次只开一个。两后端相互独立，可只开其中一个。

## 新增 flags

| flag | 默认 | 说明 |
|---|---|---|
| `-tts-backend` | `http` | `http` = 原 OpenAI/MeloTTS 服务；`go` = 进程内 `tts/melotts` |
| `-asr-backend` | `http` | `http` = 原 FunASR OpenAI 服务；`go` = 进程内 `stt/sensevoice` |
| `-melotts-dir` | `/opt/light-tts/models/vits-melo-tts-zh_en` | go TTS 模型目录 |
| `-sensevoice-dir` | `/opt/asr-go/models/sensevoice` | go ASR 模型目录 |
| `-asr-model` | `sensevoice` | **双语义**：http=FunASR 模型名（原行为）；go=`auto|fp32|int8`，默认 `sensevoice` 等价 `auto` |
| `-asr-vad` | `true` | **go ASR 长音频分段**（Silero VAD + 能量回退）；`false`=关闭（整段识别；42 s ~9.7–9.8 GB 必 OOM，仅对比/排查）。http 模式忽略 |
| `-vad-model` | `""` | Silero VAD v5 ONNX 路径（go ASR）；空=按 `-sensevoice-dir` 自动查找（`<dir>/vad/silero_vad.onnx`、`<dir>/silero_vad.onnx`、父目录 `vad/`），找不到则能量分段；显式路径不存在时由 `stt/vad` 加载失败→默认回退能量（日志 `vad_err`；如需强制报错可用库层 `StrictVAD`，本二进制未暴露） |
| `-vad-max-seconds` | `10` | go ASR 长音频单段上限秒（允许 2–15；短音频 ≤该值原样单段；N150 建议 ≤10，留余量可 8） |

- `-asr-url` / `-tts-url` / `-tts-model` / `-tts-voice` 在对应 go 后端启用时不参与推理，但保留
  以兼容旧启动脚本。
- `-asr-vad` / `-vad-model` / `-vad-max-seconds` 仅影响 go ASR 后端的**长音频**路径；≤10 s 音频
  原样单段（不跑 VAD、不裁静音），短音频行为不变。非法 `-vad-max-seconds` 在 `configureGoBackends`
  创建分段器时报错（`log.Fatalf`）；`-asr-vad=false` 时不查找/加载 VAD。
- 非法的 `-tts-backend` / `-asr-backend`、go 模式缺少目录/模型、go 模式下非法 `-asr-model`
  在启动时直接失败（`log.Fatalf`），不会静默回退 HTTP。
- go ASR 固定 `Language=auto`、`ITN=false`（自动语种、无标点），与现网 FunASR 服务对齐；
  没有新增语言/ITN flags。

## go 模式行为

### TTS（`tts/melotts`）

- 整段：`Synthesize` → `float32ToPCM16` → `wavData`；现有 `/api/tts` 仍调用 `encodeWAV` 输出 WAV。
- 流式：`openTTSStream` 改用 `SynthesizeStream` + `io.Pipe`；每完成一句写出一段 raw PCM16
  （小端），返回 `ttsStream.format={44100,2,1}`；现有 `speak` / `/api/tts/stream` 的
  `readFirstPCM`、`audio-start`、`audio-chunk`、`audio-stop` 逻辑不变。
- 默认 `speed=1.0`、`silence_scale=0.2` 来自 bridge 共享 settings；桥接层传
  `WithSynthSpeed`、`WithSynthSilenceScale`；`speed != 1` 时按 sherpa 覆盖
  `length_scale=1/speed`；`ScaleSilence` 在 `tts/melotts` 内逐句执行。
- 采样率固定 **44100 Hz 单声道**（当前 MeloTTS 模型）；流式路径 `format.Rate` 用此常量，
  WAV 路径用 `Result.SampleRate`。
- PCM16：`float32ToPCM16` 先夹到 `[-1,1]`，乘 `32767` 后向零截断（不四舍五入），与现网
  `melo_openai_api.py` 的 WAV 口径 `(clip*32767).astype("<i2")` 一致；模型输出经 tanh 在
  `[-1,1]`，无额外削波差异；NaN 防御为 0。
- 流式取消：UI 客户端断开（ctx 取消）会关闭 pipe 读端，读端立即返回；当前句已开始的模型
  计算无法中断，但不再开始下一句。
- 句首延迟 = 第一句推理时间；没有句内流式。

### ASR（`stt/sensevoice`）

- `transcribe` → `transcribeGo`：把 bridge 收到的 **16 kHz / mono / 16-bit PCM** 转 `[]int16`
  （小端）→ `goBackendState.asrLong.TranscribeInt16`（`stt/sensevoice.LongTranscriber`）→ `res.Text`；
  不经过 HTTP。`asrLong` 在 `configureGoBackends` 中与 `Recognizer` 一起创建（VAD 只加载一次）。
- **短音频（≤ `-vad-max-seconds`，默认 10 s）**：`vad.Split` 返回整段，`LongTranscriber` 只调用
  一次 `Recognizer.Transcribe`，结果与旧 `Recognizer.TranscribeInt16` 完全一致（2 s 烟测仍
  `开饭时间`，1.09 GB）；不跑 VAD、不裁静音。
- **长音频（>10 s）**：Silero VAD v5（纯 Go；`-vad-model` 或 `stt/vad.DiscoverModelPath` 自动
  发现）检测语音岛、合并 ≤1 s 停顿；>10 s 的岛在低概率/低能量帧切分；长静音跳过；每段独立
  识别后拼接文本（中文直接拼、英文/韩文词间补空格）。纯静音长音频不调用 ASR，返回空文本。
  VAD 缺失/加载/推理失败自动回退能量分段（日志 `ASR long-audio segmentation: ... vad_err=...`）。
  无 overlap，段间不重复；上下文不跨段，边界可能有极少数词/空格差异。
- 输出 `ITN=false`、`Language=auto`（与现网 FunASR 无标点、自动语种一致）。`stt/sensevoice`
  与 FunASR 是同一模型但解码/后处理实现不同，文本可能有差异；int8 可能有精度退化（如英文
  `gold`→`code`）。替换现网前需做生产语料回归。
- **格式要求**：go ASR 只接受 16k/mono/16-bit；其它格式在 `transcribeGo` 直接报错，不做
  隐式重采样/混音。UI 的 ffmpeg 路径已统一转 16k mono；Home Assistant 的 Wyoming 通常也是
  16k mono s16le。若上游发 44.1k/立体声，go 后端会报错（HTTP 后端交 FunASR 处理），这是已知差异。
- **UI 上传**：go 模式下，若上传的是 **16k/单声道/16-bit PCM WAV**（`.wav` 且 `parseWAV`
  成功），直接用 WAV 内 PCM，**不调用 ffmpeg**；其它格式（mp3/m4a/44.1k/立体声/24-bit 等）
  仍走 ffmpeg → 16k mono s16le；http ASR 模式也仍走 ffmpeg。
- **长音频默认分段**（`-asr-vad=true`）：单段 ≤10 s，内存不再随总时长增长到整段；42 s int8 本机
  实测 40.81 s / **2981.4 MB**（整段 int8 47.92 s / 9.78 GB；详见下"长音频分段 go ASR 烟测"）。
  桥接层保留原有 32MB PCM 限制（Wyoming）和 UI 60s 限制（UI 上传的 42 s 在 60 s 内）。
  `-asr-vad=false` 恢复整段识别，42 s 约 9.7–9.8 GB 必 OOM，仅对比/排查；若 VAD 未测到但音频
  非静音（如纯音/异常），`stt/vad` 会回退能量分段，不会整段丢弃。
- VAD 模型：`silero_vad.onnx`（2.2 MB，MIT；不在仓库）需复制到模型目录的 `vad/` 或父目录 `vad/`
  （自动发现）；未找到则能量分段（仍可用，静音/噪声/异常音频鲁棒性略弱）；`-vad-model` 可显式指定。
- 单请求串行：`bridge.asrMu` + `Recognizer` 内部 Session 锁；并发请求排队，不并发推理。
  分段识别期间持有 `bridge.asrMu`，整段长音频请求会阻塞其它 ASR 请求（与旧行为一致）。

### 公共行为

- 设置、`/api/settings`、UI、Wyoming 协议、`buildInfo` 内容未改；go 模式只替换
  `transcribe`/`synthesize`/`openTTSStream` 的后端实现。
- `buildInfo` 仍报告 FunASR/MeloTTS/sherpa-onnx 2.0.4 描述（未按后端动态改写），便于 Home
  Assistant 无需重新发现；实际后端看启动日志 `TTS backend: ...` / `ASR backend: ...`。
- go 模式不产生原 Python 服务的 `X-Gen-Seconds`/`X-Audio-Seconds`/`X-RTF` 响应头；现有
  bridge/UI 不依赖。
- WAV 与流式 PCM 都使用同一 `float32ToPCM16`（WAV 口径）。Python 流式路径是“先乘后 clip
  到 -32768”，与 WAV 口径只在样本超出 [-1,1] 时可能差 1；模型 y 经 tanh 不会触发。

## 内存 / 性能（本机实测，非 N150）

本机 4 vCPU 容器、Go 1.26.8。默认构建的 TTS 已含 conv1d 的 im2col+GEMM 优化；
以下双 go 联合烟测使用 `GOMEMLIMIT=3GiB`、串行、只跑 `"。"` 与 2s `zh.wav`，
**没有跑 v00/长音频**（长音频 42 s 分段烟测见下节）；数据不代表 N150。

### 双 go 联合烟测（最新，2026-12-24）

| 场景 | 结果 | 峰值 RSS |
|---|---|---:|
| `TestGoBothSmoke`（`BRIDGE_GO_BOTH_SMOKE=1`；同一 bridge 同时加载两模型） | 加载 0.65s；TTS 整段 1.48s（11264 样本）；TTS 流式 1.47s（2252 样本）；ASR 2.07s；第二次 ASR 2.06s（`开饭时间`） | **2314.4MB**（测试进程 VmHWM） |
| 二进制 + Web API（loopback 18304/17864；`PATH=/nonexistent`） | `/api/tts` 1.46s / 4548B WAV（2252 帧）；`/api/tts/stream` 1.45s / 4504B raw PCM；`/api/asr` 1.93s → `开饭时间` | **1,991,176kB ≈ 1.9GB**（整进程 VmHWM） |

两次验证都先加载两个模型再串行调用；ASR 二次调用仍正常，未发现初始化顺序/并发问题
（bridge 的 `asrMu`/`ttsMu` 与 `tts/melotts`、`stt/sensevoice` 内部 Session 都会串行化）。
WAV 响应 44100Hz/mono/16-bit；流式响应头 `X-Audio-Sample-Rate: 44100`、`Width: 2`、
`Channels: 1`；ASR `PATH=/nonexistent` 仍成功，证明 16k WAV 快速路径不依赖 ffmpeg。

### 长音频分段 go ASR 烟测（2026-12-24 18:10–18:15，int8，GOMEMLIMIT=3GiB）

`TestGoASRLongSmoke`（`BRIDGE_GO_LONG_SMOKE=1`）走 bridge 的 `configureGoBackends` +
`transcribeGo`（Wyoming 与 UI 共用），VAD 自动发现 `work/.../vad/silero_vad.onnx`，默认 10 s。

| 场景 | 分段/文本 | 结果 | 峰值 RSS（VmHWM） |
|---|---|---|---:|
| 42 s `long_3x13s_42s.wav`（`TestGoASRLongSmoke`，int8） | 5 段（约 8.83/8.74/7.07/9.15/7.93 s）；3× 标准文案，**与整段基线逐字一致**（198 rune） | **40.81 s（RTF 0.972）** | **2981.4 MB** |
| 2 s `zh.wav`（`TestGoASRSmoke`，int8，重跑） | 原样单段；`开饭时间` | 2.39 s（含加载；infer 2.05 s） | 1090.9 MB |

对照（来自 `stt/sensevoice/PERF.md`）：int8 整段 42 s 47.92 s / 9.78 GB；fp32 整段 42 s 46.08 s /
9.70 GB；故分段后 42 s 峰值约 1/3.3，且本机耗时少约 7 s。本机 42 s 分段峰值略低于 3 GB
（`GOMEMLIMIT=3GiB`）；N150（8 GB）尚未实测，若同进程还开 TTS（~0.9 GB）总峰值约 3.8–3.9 GB；
建议 N150 上 ASR/TTS 拆进程或 `-vad-max-seconds=8` 留余量，并用 systemd `MemoryHigh/MemoryMax` 兜底。
**不要**用 `-asr-vad=false` 跑 42 s；**不要**与其它大型 TTS/模型测试并发。

### 单后端 / 较早开发副本记录（历史参考）

| 烟测 | 模型 | 结果 | 峰值 RSS（VmHWM） |
|---|---|---|---:|
| TTS `Synthesize("。", speed=1.0, silence=1.0)`（较早） | MeloTTS FP32 | 11264 样本 / 22528B PCM，2.31s | 880.2 MB |
| TTS `SynthesizeStream("。")`（较早，settings silence=0.2） | MeloTTS FP32 | 2252 样本 / 4504B raw PCM，2.19s | 同上 |
| ASR 2s `zh.wav`（单后端，int8，auto/no-ITN） | SenseVoice int8 | 文本 `开饭时间`；加载 0.81s，推理 2.88s | 1082.1 MB |

- TTS 最新专项数据见 `tts/melotts/README.md`：v00 默认 5.29s / `GOEXPERIMENT=simd` 2.44s；
  短文本 `"。"` 默认 1.50s / SIMD 0.70s（本机）。**N150 未实测**，绝对耗时会更慢。
- ASR int8 2s 本机约 1.1GB；13.6s int8 可达 ~3.2GB、fp32 ~5.2GB；42s 单段 ~9.7–9.8GB（来自
  `stt/sensevoice/PERF.md`，整段未重跑）。**长音频 42 s 分段后**本机 int8 约 40.8 s / **2.98 GB**，
  文本 3× 正确；`-asr-vad=false` 时仍是整段高风险路径。
- 两个 go 后端同时启用：本机短句峰值约 **1.9–2.3GB**；N150 只有 8GB，还要给系统与回滚用
  Python 服务留余量。`GOMEMLIMIT` 是软限制，部署用 systemd `MemoryHigh/MemoryMax` 兜底
  （见 `deploy/`）。生产不要并发多请求；N150 切生产前必读 `deploy/README.md` 的风险/验收门槛。
- 本机是 AMD Zen5，N150 是 4×Gracemont；**N150 纯 Go 性能/内存尚未实测**。

## 单二进制范围与遗留

**单二进制现在包含**：Wyoming 协议服务 + Web UI（HTTP API + 内嵌 `index.html`）+ HTTP 后端
客户端 + 进程内 `tts/melotts` + 进程内 `stt/sensevoice` + WAV/raw PCM16 编解码。模型权重
（170MB TTS / 229MB int8 ASR）仍外置，不内嵌。双 go 联合烟测已在本机通过（见上）；
**N150 尚未部署/未实测**，部署材料见 `deploy/README.md`。

仍不是最终生产形态：

1. **HTTP 默认后端保持现网行为**；此时仍需 Python MeloTTS/FunASR 服务。go 模式下推理不需
   Python，但 UI **非 WAV 上传仍可能依赖 ffmpeg**；只有 16k mono PCM16 WAV 走纯 Go 快速路径。
   Wyoming/UI 的上游 44.1k 等格式转换也仍由调用方/ffmpeg 负责。
2. **单二进制收尾方向**：把 ffmpeg 替换为纯 Go 解码/重采样，或明确前端只收 16k WAV/PCM；
   将 go 后端设为默认并停止部署 Python 服务；在 N150 上实测后再切流量。
3. **已部署 N150 生产试运行**：`/opt/light-tts/models/...`、`/opt/asr-go/models/...` 本次未部署/未改动；
   N150 上的纯 Go RTF/内存未测。TTS 慢；ASR 长音频已默认分段（本机 int8 42 s 峰值 ~2.98 GB、
   40.8 s），但 N150 绝对耗时预计慢 2–3 倍，当前仍不能直接替代现网。
4. **ASR 精度/文本差异**：int8 可能退化；`stt/sensevoice` 与 FunASR 解码/后处理不同；替换前
   需 CER/WER 回归。
5. **ASR 格式**：仅 16k mono 16-bit；非该格式 go 后端报错。
6. **go 模式下 `-asr-model` 双语义**（http=FunASR 模型名，go=auto|fp32|int8）；启动日志会
   打印实际后端/模型/format。
7. **未做**：N150 实际部署/systemd 生效、完整 Wyoming 逐条协议测试、TTS/ASR 并发内存压测、
   重采样、模型热加载、按后端动态 `buildInfo`、分段/时间戳结果 API。已做：Silero VAD v5 纯 Go +
   能量回退长音频分段（`stt/vad` + `LongTranscriber`，go ASR 默认开启、单段 ≤10 s）。N150 部署
   计划见 `deploy/README.md`（只读核查、构建、模型上传、备用端口预览、切换/回滚；**均未执行**）。
8. 本目录的 smoke 数字来自本机（AMD Zen5）；N150 上必须重跑短句/2s/长音频分段验证后再考虑切生产。
   42 s 长音频在 8GB N150 上：默认分段（int8，本机 ~2.98 GB；N150 未实测）可用，但不要
   `-asr-vad=false` 整段，也不要与 TTS/其它模型测试并发；VAD 模型（2.2 MB）需复制到 N150。

## 测试

默认（不加载模型）：

```bash
cd $LOCAL_REPO
go test ./cmd/wyoming-bridge -v -count=1
```

覆盖：默认 http 后端的 TTS 请求字段/WAV/流式 PCM/ASR multipart/错误状态码/流取消；后端名与
`-asr-model` 映射；`float32ToPCM16`；16k WAV 快速路径；UI `/api/tts`、`/api/tts/stream`。
当前结果：**8 个回归测试 PASS，4 个模型 smoke（TTS/ASR/双 go/长音频）默认 Skip**（约 0.01s；
回归含新增 `TestBuildGoVADConfig`）。

go 后端模型烟测（门控、默认 Skip、串行、不要并发；**各模型 smoke 不要彼此并发或与其它重任务同时跑**）：

```bash
cd $LOCAL_REPO
# TTS：只加载 MeloTTS；"。" 极短输入
BRIDGE_GO_SMOKE=1 MELOTTS_SMOKE_DIR=$LOCAL_WORK/tts-model GOMEMLIMIT=2GiB \
  go test ./cmd/wyoming-bridge -run '^TestGoTTSSmoke$' -v -count=1 -timeout 240s

# ASR：只加载 int8 SenseVoice；2s zh.wav，预期 "开饭时间"
BRIDGE_GO_SMOKE=1 \
  SENSEVOICE_SMOKE_DIR='$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17' \
  GOMEMLIMIT=2GiB go test ./cmd/wyoming-bridge -run '^TestGoASRSmoke$' -v -count=1 -timeout 180s

# 双 go 联合：同一 bridge 同时加载两模型（本机峰值 ~2.3GB；8GB 机器谨慎，勿并发）
BRIDGE_GO_BOTH_SMOKE=1 MELOTTS_SMOKE_DIR=$LOCAL_WORK/tts-model \
  SENSEVOICE_SMOKE_DIR='$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17' \
  GOMEMLIMIT=3GiB go test ./cmd/wyoming-bridge -run '^TestGoBothSmoke$' -v -count=1 -timeout 240s

# 长音频 42 s 分段（只加载 go ASR + VAD；本机 int8 峰值 ~2.98GB、~40.8 s；独立进程、串行）
BRIDGE_GO_LONG_SMOKE=1 GOMEMLIMIT=3GiB \
  SENSEVOICE_SMOKE_DIR='$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17' \
  SENSEVOICE_LONG_WAV='$LOCAL_WORK/models/sensevoice/audios/long_3x13s_42s.wav' \
  go test ./cmd/wyoming-bridge -run '^TestGoASRLongSmoke$' -v -count=1 -timeout 4m
```

可选环境变量：`MELOTTS_SMOKE_DIR`/`MELOTTS_MODEL_DIR`、`SENSEVOICE_SMOKE_DIR`/
`SENSEVOICE_MODEL_DIR`、`SENSEVOICE_SMOKE_WAV`（默认 `<dir>/test_wavs/zh.wav`）、
`BRIDGE_GO_LONG_SMOKE`、`SENSEVOICE_LONG_WAV`（默认 `audios/long_3x13s_42s.wav`，其次
`audios/n150_sample_tts_fp32.wav`）、`SENSEVOICE_LONG_MAX_SECONDS`、`SILERO_VAD_MODEL`。

烟测记录（2026-12-24，本机；已整理进 fork 的 `cmd/wyoming-bridge`）：

- `go test ./cmd/wyoming-bridge -v -count=1`：8 个回归 PASS，4 个 smoke Skip。
- `TestGoTTSSmoke`：PASS；较早单后端两次 `"。"` 推理共 5.23s，peak RSS 880.2MB。
- `TestGoASRSmoke`：PASS；int8 2s 文本 `开饭时间`，peak RSS 1082.1MB（2026-12-24 18:13 重跑：
  PASS，`开饭时间`，VmHWM 1090.9 MB；启用 VAD 自动发现但短音频透传，未影响旧路径）。
- `TestGoASRLongSmoke`（2026-12-24 18:12，`BRIDGE_GO_LONG_SMOKE=1`，int8，`GOMEMLIMIT=3GiB`）：
  PASS；42 s 5 段，`transcribeGo` 40.81 s（RTF 0.972），VmHWM 2981.4 MB；文本为 3× 标准文案，
  与整段基线逐字一致；VAD 自动发现 `work/.../vad/silero_vad.onnx`（mode=silero+energy）。
- `TestGoBothSmoke`：PASS；7.73s，load 0.65s / TTS 1.48s / stream 1.47s / ASR 2.07s+2.06s，
  peak RSS 2314.4MB。
- 默认 HTTP 二进制：启动正常，`/api/settings` GET/PUT、`/` 200（从 `/` 启动仍能加载内嵌 UI）。
- go 模式二进制（双 go，`PATH=/nonexistent`）：`/api/tts` `"。"` → 200/4548B WAV
  （44100/mono/16-bit，2252 帧）；`/api/tts/stream` → 200/4504B raw PCM；`/api/asr` 2s WAV →
  `{"text":"开饭时间"}`；整进程 VmHWM 1,991,176kB（≈1.9GB）。

## 文件

- `main.go`：Wyoming 协议、HTTP 后端、UI 启动、flags 与 bridge 核心类型；新增后端分支。
- `settings.go`：TTS 设置持久化（原 bridge 代码，未改）。
- `ui.go`：Web UI/HTTP API；go ASR 的 16k WAV 快速路径（其余仍 ffmpeg）。
- `go_backends.go`：go 后端加载/校验、`buildGoVADConfig`、`transcribeGo`（经 `LongTranscriber`）、
  `synthesizeGo`、`openGoTTSStream`、`float32ToPCM16`、WAV 快速路径 helper。
- `web/index.html`：原 bridge UI（`//go:embed web/index.html` 内嵌）。
- `bridge_http_test.go`：HTTP 回归/纯函数测试。
- `smoke_go_test.go`：门控真实模型 smoke（TTS、ASR、双 go 联合）。
- `go_asr_long_test.go`：`TestBuildGoVADConfig`（分段配置/自动发现/关闭）+ 门控
  `TestGoASRLongSmoke`（42 s/13.6 s go ASR 长音频）。
- `deploy/README.md`：N150 部署准备清单（只读核查、Go 构建/并排安装、模型上传/校验、备用端口
  预览、切换/回滚、风险与验收门槛）；`deploy/*.service` 为 systemd 示例；
  `deploy/*.sha256` 为模型校验清单。
- `README.md`：本文件。

未改 fork 其它代码（`tts/`、`stt/`、`onnx/`、`internal/`、`cmd/voice-api` 等）；无需修改根
`go.mod`；未改 `$OLD_BRIDGE`；未碰 N150；未 commit。

## Web 流式 ASR 会话（伪流式，VAD 分段）

Web UI 不再由前端固定每 2 秒切录音。浏览器用 Web Audio 采集 PCM（重采样到 16 kHz/单声道/16-bit），持续 POST 原始 PCM 块；后端用在线 Silero VAD（`stt/vad.Stream`）按静音边界切段，再由现有 SenseVoice 识别并返回累计文本：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/asr/stream` | 创建会话，返回 `{"session_id":"..."}`；最多 8 个活跃会话，空闲 2 分钟过期 |
| POST | `/api/asr/stream/{id}/chunk` | body 为 raw PCM16LE（16 kHz 单声道，偶数长度，单块 ≤64KB），返回 `{"text":"...","final":false}` |
| POST | `/api/asr/stream/{id}/finish` | 冲洗尾段并返回最终文本 `{"text":"...","final":true}`，随后删除会话 |
| DELETE | `/api/asr/stream/{id}` | 取消会话 |

保护与边界：

- 单个会话 PCM 上限 60 秒；会话创建过多返回 429，UI ASR/TTS 并发槽位被占用返回 429 + `Retry-After`；
- VAD 优先（Silero ONNX）；Silero 失败/缺失回退能量；VAD 判静音但能量明显时连续 4 帧（128 ms）能量覆盖；
- 连续语音最长 4s 强制出段；流式 UI 的静音阈值 0.6s（离线长音频仍用 1.0s）；
- `finish` 时对 ≤20s 的音频做整段重识别校正，让最终文本与离线结果对齐；流式中间文本仍保留在过程中显示；>20s 保留流式分段结果；
- `finish` 时若整个会话没有出过文本但音频有能量（RMS≥0.001），对整段兜底识别一次；纯静音不触发，避免静音被解码成短 token；
- 原 `/api/asr`（整文件 multipart）仍保留；旧 UI/外部客户端兼容，但同样受并发槽位/大小限制。
