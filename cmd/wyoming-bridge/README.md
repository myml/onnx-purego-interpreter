# cmd/wyoming-bridge：单二进制 Wyoming + Web UI + 进程内 MeloTTS/SenseVoice（原型）

本目录把原 `/root/n150/wyoming-bridge` 服务整理进 fork，验证“**单个 Go 二进制同时提供
Wyoming + Web UI + 进程内纯 Go TTS/ASR**”的可行性。

- 默认仍是 **HTTP 后端**（FunASR OpenAI / MeloTTS OpenAI），行为与原 bridge 一致，不加载任何模型。
- 可选 `-tts-backend=go` / `-asr-backend=go`：进程内直接调用 fork 的 `tts/melotts`、
  `stt/sensevoice`；不需要 Python、cgo、OpenFST C++。
- Web UI 的 `index.html` 通过 `//go:embed web/index.html` 内嵌，**从任意工作目录启动都可访问**；
  Wyoming 与 HTTP UI 由同一个进程监听。
- **尚未部署 N150**；生产 `/root/n150/wyoming-bridge` 与 N150 均未改动。这是原型，不是最终
  生产形态（见“遗留/限制”）。
- 与 `cmd/voice-api`（OpenAI 兼容 voice-api）互补；本目录只做 bridge 进程内后端。

## 构建与运行

在 fork 根目录执行（Go 1.26+）：

```bash
cd /root/n150/onnx-purego-interpreter
go build ./cmd/wyoming-bridge           # 生成当前目录下的 wyoming-bridge
go build -o /tmp/wyoming-bridge ./cmd/wyoming-bridge   # 或指定输出到别处
```

本目录直接使用 fork 根模块，无需 `replace`；依赖仅 fork 内包、`golang.org/x/text`、
`google.golang.org/protobuf`（根 `go.mod` 已声明）。测试：

```bash
go test ./cmd/wyoming-bridge -v -count=1   # 默认轻量，2 个模型 smoke 自动 Skip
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
  -tts-backend=go -melotts-dir=/root/n150/work/tts-model \
  -asr-backend=http \
  -listen 127.0.0.1:18301 -ui-listen 127.0.0.1:17861 \
  -settings-file /tmp/wb-go-tts.json
```

本机模型目录：`/root/n150/work/tts-model`（含 `model.onnx`、`lexicon.txt`、`tokens.txt`、
`date.fst`/`number.fst`/`phone.fst`/`new_heteronym.fst`）。N150 默认路径是
`/opt/light-tts/models/vits-melo-tts-zh_en`（尚未在本原型中部署/验证）。

### 3) 只开进程内 ASR（TTS 仍 HTTP；优先 int8）

```bash
go run ./cmd/wyoming-bridge \
  -asr-backend=go -asr-model=int8 \
  -sensevoice-dir=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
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
  -melotts-dir=/root/n150/work/tts-model \
  -sensevoice-dir=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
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

- `-asr-url` / `-tts-url` / `-tts-model` / `-tts-voice` 在对应 go 后端启用时不参与推理，但保留
  以兼容旧启动脚本。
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
  （小端）→ `Recognizer.TranscribeInt16` → `res.Text`；不经过 HTTP。
- 输出 `ITN=false`、`Language=auto`（与现网 FunASR 无标点、自动语种一致）。`stt/sensevoice`
  与 FunASR 是同一模型但解码/后处理实现不同，文本可能有差异；int8 可能有精度退化（如英文
  `gold`→`code`）。替换现网前需做生产语料回归。
- **格式要求**：go ASR 只接受 16k/mono/16-bit；其它格式在 `transcribeGo` 直接报错，不做
  隐式重采样/混音。UI 的 ffmpeg 路径已统一转 16k mono；Home Assistant 的 Wyoming 通常也是
  16k mono s16le。若上游发 44.1k/立体声，go 后端会报错（HTTP 后端交 FunASR 处理），这是已知差异。
- **UI 上传**：go 模式下，若上传的是 **16k/单声道/16-bit PCM WAV**（`.wav` 且 `parseWAV`
  成功），直接用 WAV 内 PCM，**不调用 ffmpeg**；其它格式（mp3/m4a/44.1k/立体声/24-bit 等）
  仍走 ffmpeg → 16k mono s16le；http ASR 模式也仍走 ffmpeg。
- 无 VAD/分段/最大时长；桥接层保留原有 32MB PCM 限制（Wyoming）和 UI 60s 限制；SenseVoice
  长音频内存增长很快（42s 单段约 9.7GB，见 `stt/sensevoice/PERF.md`）。生产必须上游切段。
- 单请求串行：`bridge.asrMu` + `Recognizer` 内部 Session 锁；并发请求排队，不并发推理。

### 公共行为

- 设置、`/api/settings`、UI、Wyoming 协议、`buildInfo` 内容未改；go 模式只替换
  `transcribe`/`synthesize`/`openTTSStream` 的后端实现。
- `buildInfo` 仍报告 FunASR/MeloTTS/sherpa-onnx 2.0.4 描述（未按后端动态改写），便于 Home
  Assistant 无需重新发现；实际后端看启动日志 `TTS backend: ...` / `ASR backend: ...`。
- go 模式不产生原 Python 服务的 `X-Gen-Seconds`/`X-Audio-Seconds`/`X-RTF` 响应头；现有
  bridge/UI 不依赖。
- WAV 与流式 PCM 都使用同一 `float32ToPCM16`（WAV 口径）。Python 流式路径是“先乘后 clip
  到 -32768”，与 WAV 口径只在样本超出 [-1,1] 时可能差 1；模型 y 经 tanh 不会触发。

## 内存 / 性能（本机开发副本实测，非 N150）

本机 4 vCPU 容器、Go 1.26.8、`GOMEMLIMIT=2GiB`，串行、每次只启用一个 go 后端
（整理进 fork 前的同一份源码测得）：

| 烟测 | 模型 | 结果 | 峰值 RSS（VmHWM） |
|---|---|---|---:|
| TTS `Synthesize("。", speed=1.0, silence=1.0)` | MeloTTS FP32 | 11264 样本 / 22528B PCM / 22572B WAV，**2.31s** | 880.2 MB |
| TTS `SynthesizeStream("。")`（settings silence=0.2） | MeloTTS FP32 | 2252 样本 / 4504B raw PCM，**2.19s** | 同上 |
| ASR 2s `zh.wav`（截前 32000 样本，int8，auto/no-ITN） | SenseVoice int8 | 文本 `开饭时间`；加载 **0.81s**，推理 **2.88s** | 1082.1 MB |

- TTS 相比早期调研的 31–47s 已快很多（当前 fork 解释器已多轮优化），但仍是**秒级/句**；长句、
  多句线性累加；`"。"` 是极短输入，不代表生产文本性能。
- ASR int8 2s ≈ 2.9s、~1.1GB；fp32 2s 之前独立实验 ~1.6s 但 ~3.9GB；13.6s int8 可达 ~3.2GB、
  fp32 ~5.2GB；42s 单段 ~9.7GB（来自 `stt/sensevoice/PERF.md`，本次未重跑）。
- **两个 go 后端同时启用**：TTS ~0.9GB + ASR int8（2s 峰值 ~1.1GB；长音频更高）+ bridge
  自身；8GB N150 上还要给系统/其它服务留余量。生产不要同时常驻两个纯 Go 后端，也不要并发
  多请求；验证时一次只开一个。
- 本机数据不代表 N150；N150 纯 Go 性能/内存尚未实测。

## 单二进制范围与遗留

**单二进制现在包含**：Wyoming 协议服务 + Web UI（HTTP API + 内嵌 `index.html`）+ HTTP 后端
客户端 + 进程内 `tts/melotts` + 进程内 `stt/sensevoice` + WAV/raw PCM16 编解码。模型权重
（170MB TTS / 229MB int8 ASR）仍外置，不内嵌。

仍不是最终生产形态：

1. **HTTP 默认后端保持现网行为**；此时仍需 Python MeloTTS/FunASR 服务。go 模式下推理不需
   Python，但 UI **非 WAV 上传仍可能依赖 ffmpeg**；只有 16k mono PCM16 WAV 走纯 Go 快速路径。
   Wyoming/UI 的上游 44.1k 等格式转换也仍由调用方/ffmpeg 负责。
2. **单二进制收尾方向**：把 ffmpeg 替换为纯 Go 解码/重采样，或明确前端只收 16k WAV/PCM；
   将 go 后端设为默认并停止部署 Python 服务；在 N150 上实测后再切流量。
3. **未部署 N150**：`/opt/light-tts/models/...`、`/opt/asr-go/models/...` 本次未部署/未改动；
   N150 上的纯 Go RTF/内存未测。TTS 慢、ASR 长音频内存大，当前不能直接替代现网。
4. **ASR 精度/文本差异**：int8 可能退化；`stt/sensevoice` 与 FunASR 解码/后处理不同；替换前
   需 CER/WER 回归。
5. **ASR 格式**：仅 16k mono 16-bit；非该格式 go 后端报错。
6. **go 模式下 `-asr-model` 双语义**（http=FunASR 模型名，go=auto|fp32|int8）；启动日志会
   打印实际后端/模型/format。
7. **未做**：N150 部署、systemd、完整 Wyoming 逐条协议测试（本原型做编译 + HTTP 回归 + 关键句
   go 烟测 + UI `/api/tts`、`/api/tts/stream`、`/api/asr` 烟测）、TTS/ASR 并发内存压测、VAD/
   切段/重采样、模型热加载、按后端动态 `buildInfo`。
8. 本目录的 smoke 数字来自开发副本；整理进 fork 后只重跑了默认轻量测试与构建，未在 fork 内
   重新跑模型 smoke（避免与其它模型测试并发/内存压力）。

## 测试

默认（不加载模型）：

```bash
cd /root/n150/onnx-purego-interpreter
go test ./cmd/wyoming-bridge -v -count=1
```

覆盖：默认 http 后端的 TTS 请求字段/WAV/流式 PCM/ASR multipart/错误状态码/流取消；后端名与
`-asr-model` 映射；`float32ToPCM16`；16k WAV 快速路径；UI `/api/tts`、`/api/tts/stream`。
当前结果：**7 个回归测试 PASS，2 个模型 smoke 默认 Skip**（约 0.01s）。

go 后端模型烟测（门控、默认 Skip、串行、不要并发；**不要与其它模型测试或长音频同时跑**）：

```bash
cd /root/n150/onnx-purego-interpreter
# TTS：只加载 MeloTTS；"。" 极短输入
BRIDGE_GO_SMOKE=1 MELOTTS_SMOKE_DIR=/root/n150/work/tts-model GOMEMLIMIT=2GiB \
  go test ./cmd/wyoming-bridge -run '^TestGoTTSSmoke$' -v -count=1 -timeout 240s

# ASR：只加载 int8 SenseVoice；2s zh.wav，预期 "开饭时间"
BRIDGE_GO_SMOKE=1 \
  SENSEVOICE_SMOKE_DIR='/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17' \
  GOMEMLIMIT=2GiB go test ./cmd/wyoming-bridge -run '^TestGoASRSmoke$' -v -count=1 -timeout 180s
```

可选环境变量：`MELOTTS_SMOKE_DIR`/`MELOTTS_MODEL_DIR`、`SENSEVOICE_SMOKE_DIR`/
`SENSEVOICE_MODEL_DIR`、`SENSEVOICE_SMOKE_WAV`（默认 `<dir>/test_wavs/zh.wav`）。

开发副本烟测记录（2026-12-24，本机）：

- `go test ./...`：7 个回归 PASS，2 个 smoke Skip。
- `TestGoTTSSmoke`：PASS；两次 `"。"` 推理共 5.23s，peak RSS 880.2MB。
- `TestGoASRSmoke`：PASS；int8 2s 文本 `开饭时间`，peak RSS 1082.1MB。
- 默认 HTTP 二进制：启动正常，`/api/settings` GET/PUT、`/` 200。
- go 模式二进制（TTS）：`/api/tts` `"。"` → 200/4548B WAV（44100/mono/16-bit，2252 帧）；
  `/api/tts/stream` → 200/4504B raw PCM，`X-Audio-Sample-Rate: 44100` 等头正确。
- go 模式二进制（ASR，启动时 `PATH=/nonexistent` 保证无 ffmpeg）：上传 2s WAV →
  `{"text":"开饭时间"}`，证明确实走纯 Go WAV 快速路径 + `stt/sensevoice`。

## 文件

- `main.go`：Wyoming 协议、HTTP 后端、UI 启动、flags 与 bridge 核心类型；新增后端分支。
- `settings.go`：TTS 设置持久化（原 bridge 代码，未改）。
- `ui.go`：Web UI/HTTP API；go ASR 的 16k WAV 快速路径（其余仍 ffmpeg）。
- `go_backends.go`：go 后端加载/校验、`transcribeGo`、`synthesizeGo`、`openGoTTSStream`、
  `float32ToPCM16`、WAV 快速路径 helper。
- `web/index.html`：原 bridge UI（`//go:embed web/index.html` 内嵌）。
- `bridge_http_test.go`：HTTP 回归/纯函数测试。
- `smoke_go_test.go`：门控真实模型 smoke。
- `README.md`：本文件。

未改 fork 其它代码（`tts/`、`stt/`、`onnx/`、`internal/`、`cmd/voice-api` 等）；无需修改根
`go.mod`；未改 `/root/n150/wyoming-bridge`；未碰 N150；未 commit。
