# voice-api — 纯 Go 的 OpenAI 兼容语音 API（ASR + TTS）

`cmd/voice-api` 是一个单进程 HTTP 服务，用本仓库的纯 Go 实现替换 wyoming-bridge 当前使用的
两个后端（FunASR OpenAI 服务 + MeloTTS OpenAI 服务）：

| 端点 | 方法 | 请求 | 响应 |
|---|---|---|---|
| `/v1/audio/speech` | POST | JSON `{model,input,voice,response_format:"wav",speed,silence_scale}` | `audio/wav`（16-bit PCM 单声道，44.1 kHz） |
| `/v1/audio/speech/stream` | POST | 同上（`response_format:"pcm"`） | 原始 s16le PCM 流（`application/octet-stream`）+ `X-Audio-*` 头 |
| `/v1/audio/transcriptions` | POST | multipart：`file`（16 kHz mono 16-bit PCM WAV）+ `model` | JSON `{"text":"..."}` |
| `/health` | GET | — | JSON：服务状态 + 两个后端启用/加载状态 |

- TTS 后端：`tts/melotts`（纯 Go 前端 + ONNX，`Synthesize` / 按句 `SynthesizeStream`）。
- ASR 后端：`stt/sensevoice`（纯 Go fbank/LFR/CMVN + ONNX + CTC，`Transcribe`）；长音频默认经
  `stt/vad`（Silero VAD v5 纯 Go + 能量回退）+ `LongTranscriber` 切成 ≤10 s 段后识别/拼接。
- 纯 Go、无 CGO、无新增第三方依赖；不修改 `tts/`、`stt/`、`onnx/` 等已有代码，仅导入。
- **尚未替代线上**：纯 Go TTS 句级串行、每句约 2 s 量级（见"性能/内存"）；ASR 长音频已默认由服务内
  VAD/能量分段（≤10 s，42 s int8 本机峰值约 2.98 GB），但尚未在 N150 实测；当前线上仍是
  FunASR + Python MeloTTS + sherpa-onnx。本服务用于验证、离线/低并发或后续替换。

## 目录

| 文件 | 说明 |
|---|---|
| `main.go` | 入口、HTTP 服务、优雅退出（SIGINT/SIGTERM，最多等 10 s） |
| `config.go` | flags、默认值、启动前校验（模型目录/文件/语种、VAD 参数；已禁用后端不校验） |
| `backends.go` | `ttsService`/`asrService` 接口、懒加载 + 失败缓存、调用锁、`/health` 状态 |
| `server.go` | 路由、请求解析/校验、WAV/流式/转写处理、OpenAI 风格 JSON 错误映射 |
| `internal/voicewav/wav.go` | 本服务专用的 WAV/PCM16 编解码（TTS 编码 WAV、ASR 严格解析 16k mono 16-bit） |
| `server_test.go`、`config_test.go` | 单元测试（fake 后端，不加载模型；含 bridge 4096 字节读取模式模拟） |
| `smoke_test.go` | 门控的真实模型烟测（默认 Skip；默认仅 `"。` 与 2 s 音频；`asr-long` 可选 42 s/13.6 s 分段） |

## 快速开始

本机模型目录（已有）：

- MeloTTS：`/root/n150/work/tts-model`（与 N150 `/opt/light-tts/models/vits-melo-tts-zh_en` 同内容）
- SenseVoice：`/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`

```bash
cd /root/n150/onnx-purego-interpreter

# 懒加载：启动时不占模型内存；首次请求才加载；默认同时启用 TTS 与 ASR
go run ./cmd/voice-api \
  -listen 127.0.0.1:7890 \
  -melotts-dir /root/n150/work/tts-model \
  -sensevoice-dir /root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -asr-model int8

# 只跑 ASR / 只跑 TTS：用开关独立禁用另一个后端（否则其目录必须存在）
go run ./cmd/voice-api -listen 127.0.0.1:7890 \
  -sensevoice-dir /root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  -asr-model int8 -enable-tts=false
go run ./cmd/voice-api -listen 127.0.0.1:7890 \
  -melotts-dir /root/n150/work/tts-model -enable-asr=false

# 生产/验收可用 -preload 在启动时加载已启用模型（配置/模型错误立即失败）
# 也可只设置环境变量 MELOTTS_MODEL_DIR / SENSEVOICE_MODEL_DIR 作为目录默认值
```

N150 路径（模型需另行复制，本服务不附带；MeloTTS 目录 N150 已有）：

```bash
# N150 上已有 MeloTTS：/opt/light-tts/models/vits-melo-tts-zh_en
# SenseVoice 需把本机 sherpa-onnx 格式目录（model.int8.onnx/model.onnx + tokens.txt）复制到 N150，
# 例如 /opt/voice-models/sensevoice/（本次未上传模型）。
voice-api -listen 127.0.0.1:7890 \
  -melotts-dir /opt/light-tts/models/vits-melo-tts-zh_en \
  -sensevoice-dir /opt/voice-models/sensevoice \
  -asr-model int8
```

### bridge 配置（先不改 bridge 本身）

`wyoming-bridge` 的 `--tts-url` 会自动派生流式端点（`strings.TrimRight(ttsURL,"/") + "/stream"`），
因此只需把 base URL 指向本服务：

```bash
wyoming-bridge \
  --asr-url http://127.0.0.1:7890/v1/audio/transcriptions --asr-model sensevoice \
  --tts-url http://127.0.0.1:7890/v1/audio/speech --tts-model melotts --tts-voice zh_CN \
  --listen 0.0.0.0:10300 --ui-listen 0.0.0.0:7860
```

- bridge 默认 `--asr-url` 是 `127.0.0.1:8001`、`--tts-url` 是 `127.0.0.1:7861`，替换时必须显式覆盖。
- `/v1/audio/speech` 用于 bridge 的非流式 `synthesizeWithOptions`（`response_format:"wav"`，`parseWAV` 读取）；
  流式 `speak()` 走 `openTTSStream` → `/v1/audio/speech/stream`（`response_format:"pcm"`）。
- ASR 走 bridge 的 `transcribe()`：multipart 字段 `file`（文件名 audio.wav）与 `model`，期望 2xx JSON `{"text":...}`；
  非 2xx 时 bridge 把响应体作为错误文本，故本服务的错误体为带 `message` 的 JSON。
- TTS 与 ASR 也可拆成两个进程/端口（N150 推荐，见"内存/启动建议"），bridge 分别指向即可。
- 测试中 `TestSpeechStreamBridgeReadPattern` 复刻 bridge 的 `parsePCMFormat` + `readFirstPCM`（`io.ReadFull(4096)`）
  + `readRestPCM`（循环 4096）读取本服务的流式响应，逐字节比对 PCM；`TestTranscriptionsSuccess` 使用与
  bridge 相同的 multipart 字段名。

## 命令行 flags

| flag | 默认 | 说明 |
|---|---|---|
| `-listen` | `127.0.0.1:7890` | HTTP 监听地址；默认仅回环，bridge 可在同机访问 |
| `-melotts-dir` | `$MELOTTS_MODEL_DIR` | MeloTTS 目录；需含 `model.onnx`、`tokens.txt`、`lexicon.txt`、`date.fst`、`number.fst`、`phone.fst`、`new_heteronym.fst` |
| `-melotts-model-file` | 空（=`model.onnx`） | 覆盖模型文件（相对 `-melotts-dir` 或绝对路径） |
| `-sensevoice-dir` | `$SENSEVOICE_MODEL_DIR` | SenseVoice 目录；需含 `model.onnx` 和/或 `model.int8.onnx` 与 `tokens.txt` |
| `-asr-model` | `auto` | `auto`（优先 fp32，其次 int8）/`fp32`/`int8`/`.onnx` 路径（相对目录或绝对） |
| `-asr-itn` | `false` | ASR 标点/数字 ITN（`text_norm=14`）；默认 false，与现网 woitn 一致 |
| `-asr-language` | `auto` | `auto/zh/en/yue/ja/ko`；建议保持 auto（强制语种可能改变边界解码） |
| `-enable-tts` | `true` | 关闭时 `/v1/audio/speech*` 返回 503 JSON `tts_disabled`；不校验 MeloTTS 目录 |
| `-enable-asr` | `true` | 关闭时 `/v1/audio/transcriptions` 返回 503 JSON `asr_disabled`；不校验 SenseVoice 目录 |
| `-preload` | `false` | 启动时立即加载已启用后端；默认懒加载 |
| `-vad` | `true` | ASR 长音频自动分段（Silero VAD + 能量回退）。`false`=关闭分段（整段识别；42 s 约 9.7–9.8 GB 必 OOM，仅对比/排查） |
| `-vad-model` | `$SILERO_VAD_MODEL`（空） | Silero VAD v5 ONNX 路径。空=自动查找（`<sensevoice-dir>/vad/silero_vad.onnx`、`<dir>/silero_vad.onnx`、父目录 `vad/`），找不到则能量分段；显式路径必须存在（启动校验） |
| `-vad-max-seconds` | `10` | 长音频分段单段上限秒（允许 2–15；短音频 ≤该值原样单段；N150 建议 ≤10，想留余量可 8） |

启动校验（`config.go`）：
- 两个后端都关闭 → 启动错误；
- 已启用但目录为空/不存在/缺必需文件 → 启动错误，并提示设置 `-melotts-dir`/`-sensevoice-dir` 或
  `-enable-tts=false`/`-enable-asr=false`；`-asr-model` 与 `-asr-language` 非法也在此报错；
- VAD：`-vad-max-seconds` 必须在 [2,15]（0 归一为 10）；显式 `-vad-model` 不存在 → 启动错误；
  `-vad-model` 为空不在启动期报错（自动发现，找不到则回退能量并打日志）；`-vad=false` 时忽略
  VAD 路径/段长校验；启动校验不加载 VAD/ASR 模型（懒加载，VAD 在 ASR 首次加载时加载）；
- 已禁用后端完全不校验（因此只跑 ASR 时不需要 MeloTTS 目录，反之亦然）。

## 请求语义

### `POST /v1/audio/speech`

```json
{"model":"melotts","input":"你好。","voice":"zh_CN","response_format":"wav","speed":1.0,"silence_scale":0.2}
```

- `input` 必填；空串/纯空白 → 400 `empty_input`。`model`、`voice` 被接受但忽略（当前单说话人中文模型）。
- `speed` 缺省 1.0，必须为有限正数 → `WithSynthSpeed`；`silence_scale` 缺省 0.2（与 N150 现服务一致）
  → `WithSynthSilenceScale`（`silence_scale=1.0` 不压缩；melotts 仅在 [0.01,10] 内生效，其余值按原样不缩放）。
- `response_format` 空或 `wav` → 返回 WAV（`Content-Type: audio/wav`，`Content-Length` 已设）；
  其它值（含 `pcm`）→ 400 `unsupported_response_format`，提示改用 `/v1/audio/speech/stream`。
- 合成结果为空/采样率非法 → 500；`melotts.ErrNoText`（无可用 token）→ 400 `no_synthesizable_text`；
  `ErrInvalidSpeed`/`ErrInvalidLengthScale` → 400；模型加载失败 → 503 `tts_unavailable`；后端被禁用 → 503 `tts_disabled`。
- WAV 由 `voicewav.EncodeWAV16` 生成：标准 44 字节头、PCM tag=1、单声道、16-bit、采样率取合成结果（44100）。
  bridge 的 `parseWAV` 仅接受 PCM tag=1 与 16-bit，本输出满足。

### `POST /v1/audio/speech/stream`

- 同 JSON；`response_format` 空或 `pcm` → 流式；其它值 → 400（提示改用 `/v1/audio/speech`）。
- 响应头（与 bridge `parsePCMFormat` 对齐，且满足需求约定）：

  ```
  Content-Type: application/octet-stream
  X-Audio-Sample-Rate: 44100
  X-Audio-Width: 2
  X-Audio-Channels: 1
  X-Accel-Buffering: no
  Cache-Control: no-store
  ```

- 响应体：原始小端 s16le PCM（无 WAV 头、无长度前缀、无 JSON），每收到 MeloTTS 的一句 `Chunk` 就
  把 float32 样本经 `Float32ToPCM16LE` 写入并 `Flush`（每句一次；结束时再 flush 一次）。
- 为避免"已发 200 后无法返回 JSON 错误"：**首句回调到达前不写响应头**；若加载失败/无可用文本/
  参数错误在首句前失败，返回正常的 JSON 4xx/5xx（bridge 的 `openTTSStream` 会读到非 2xx 并报错）。
- 若在已写出音频后失败：记录日志并 `panic(http.ErrAbortHandler)` 中止连接（客户端读到非正常结束）。
  注意 bridge 的 `readRestPCM` 把 EOF/UnexpectedEOF 都当作正常结束，因此 bridge 侧可能把"中途失败"
  当作提前结束的音频；这是 bridge 协议的已知限制，无法在 PCM 流内传达错误（见"已知限制"）。
- 首包延迟：bridge 的 `readFirstPCM` 用 `io.ReadFull(reader, 4096)`，需要累计 ≥4096 字节（或流结束）才
  返回首个音频事件；本机烟测 `"。"` 默认参数（speed=1.0, silence_scale=0.2）输出 2252 样本 = 4504 字节（略大于 4096），
  首句合成完成即触发；若某句更短（<4096 字节），bridge 会等到后续句子或流结束（bridge 行为，不是本服务丢数据）。
  注意：关闭静音压缩（silence_scale=1.0）时 `"。"` 约 22.5 KB；实际大小随文本/参数变化。

### `POST /v1/audio/transcriptions`

- `Content-Type: multipart/form-data`；字段 `file` 为 WAV（bridge 用 `CreateFormFile("file","audio.wav")`），
  `model` 字段接受但忽略（不校验模型名）。请求体上限 64 MiB；`ParseMultipartForm` 内存阈值 8 MiB
  （更大的 part 由标准库落临时文件，结束时清理）。
- WAV 必须是 **16 kHz、单声道、16-bit PCM、format tag=1**（RIFF/WAVE；允许 LIST 等额外块与奇数字节对齐）。
  其它情况返回 400 `invalid_wav`，`error.message` 列出实际格式，例如：
  - `unsupported WAV (need 16 kHz mono 16-bit PCM): 2 channels (need mono); 44100 Hz (need 16000 Hz; resample before upload, this service does not resample)`
  - `unsupported WAV (need 16 kHz mono 16-bit PCM): format tag 3 (only PCM=1 is supported)`
  - `not a RIFF/WAVE file` / `missing WAV fmt chunk` / `missing WAV data chunk` / `truncated WAV chunk "data" ...`
  - **不重采样、不混音**：bridge 发送前已按 16k mono 编码；其它采样率请先转换。
- 音频为空 → 400 `empty_audio`；不足 400 样本（25 ms）→ 400 `audio_too_short`。
- **长音频自动分段（默认开启，`-vad=true`）**：`stt/vad` + `stt/sensevoice.LongTranscriber`。
  - 音频 ≤ `-vad-max-seconds`（默认 10 s）：**原样单段**，行为与旧版本完全一致（2 s 等短音频不变）。
  - 音频 > 上限：Silero VAD v5（`-vad-model` 或自动发现）检测语音岛并合并 ≤1 s 停顿；>10 s 的
    语音岛在低概率/低能量帧切分；长静音跳过；每段独立识别后拼接文本（中文直接拼、英文/韩文词间
    补空格；详见 `stt/sensevoice/README.md`）。**纯静音长音频不调用 ASR，返回 `{"text":""}`**。
  - VAD 模型缺失/加载或推理失败：自动回退自适应能量分段（不阻止服务启动）；显式 `-vad-model`
    不存在则在启动期报错。VAD/分段模式在 ASR 首次加载时打日志：
    `voice-api: ASR long-audio segmentation: mode=... max=...s vad_loaded=...`。
  - 分段是内部实现：请求/响应格式不变，不返回 `Segments`/时间戳；分段边界可能有极少数词/空格
    差异；`-vad=false` 关闭（整段识别，42 s 约 9.7–9.8 GB 必 OOM，仅对比/排查）。
- 成功返回 `200 application/json`：`{"text":"..."}`。
  识别默认 `Language=auto`、`ITN=false`（由启动 flags 决定，不按请求覆盖）；短音频返回文本与
  `stt/sensevoice` 一致（已去 4 个 query field、`▁→空格`、删 `<|...|>`、TrimSpace）；长音频为
  各段结果按上述规则拼接的聚合文本。
- 错误：后端禁用 → 503 `asr_disabled`；加载失败/模型不可用 → 503 `asr_unavailable`；其它推理错误
  （含某段失败）→ 500 `asr_failed`。
- 不支持 multipart 外的上传方式（如直接二进制 body）、`response_format`、时间戳/分段明细；没有流式 ASR。

### `GET /health`

```json
{"status":"ok","service":"voice-api","tts":{"enabled":true,"loaded":true},"asr":{"enabled":true,"loaded":false}}
```

- `loaded=false` 且 `enabled=true` 表示尚未收到请求（懒加载）或尚未用 `-preload` 加载。
- 某已启用后端加载失败后，`error` 字段给出错误（并缓存），`status` 变为 `"degraded"`（HTTP 仍 200）。
- 长音频分段模式/VAD 加载结果只在 ASR 首次加载时输出日志（见上）；`/health` 仍只报各后端
  `enabled/loaded/error`，不包含分段状态。
- 其它方法 → 405 + `Allow: GET`；未知路径 → JSON 404 `not_found`；所有错误均为
  `{"error":{"message":...,"type":"invalid_request_error"|"server_error","code":...}}`。

## 内存 / 启动建议（尤其 N150 8 GB）

实测/文档数据（本机 4 vCPU；详见 `stt/sensevoice/PERF.md` 与 `tts/melotts/README.md`）：

| 后端 | 加载/运行内存（峰值 RSS） | 速度（本机，纯 Go） |
|---|---|---|
| SenseVoice fp32（整段，未分段） | 2 s 音频 ~3.9 GB；13.6 s ~5.2 GB；42 s **~9.7 GB** | 2 s ~1.6–2.3 s；13.6 s ~14–16 s；42 s ~46 s |
| SenseVoice int8（整段，未分段） | 2 s ~1.1 GB；13.6 s ~3.2 GB；42 s **~9.8 GB** | 2 s ~1.9 s；13.6 s ~13 s；42 s ~48 s（不更快） |
| **SenseVoice int8 + 长音频分段（默认 `-vad`，VAD）** | 13.6 s（2 段）**~2.68 GB**；42 s（5 段）**~2.98 GB**（本机 VmHWM，`GOMEMLIMIT=3GiB`） | 13.6 s ~14 s；42 s **~40.6–40.9 s（RTF≈0.97；比整段 47.9 s 更快）**；本服务 42 s HTTP 烟测 40.62 s / 2958.5 MB |
| MeloTTS 纯 Go | 本机烟测峰值 ~866 MB（`GOMEMLIMIT=3GiB`，与 stream 同进程；模型 170 MB + 前端/会话/激活） | 句级串行；本机 `"。"` 单句约 2.0 s（音频 0.051 s）；长文本按句累加 |

- **懒加载是默认**：没请求时不加载任何模型；`/health` 显示 loaded 状态。`-preload` 适合验收/生产
  （启动即暴露缺文件/坏模型）。
- **N150（4 核 E-core、8 GB）**：
  - 长音频：默认 `-vad=true` 已分段（≤10 s；本机 int8 42 s 峰值 ~2.98 GB、13.6 s ~2.68 GB）；优先
    `-asr-model int8`；**不要 `-vad=false` 跑 42 s**（整段 ~9.7–9.8 GB 必 OOM）；本机 42 s HTTP 全流程
    40.62 s，N150 预计慢 2–3 倍（未实测）；fp32 长音频分段未实测（单段预计 ~4–5 GB，不建议与 TTS 同进程）；
  - 复制 `silero_vad.onnx`（2.2 MB，MIT；不在仓库）到 `<sensevoice-dir>/vad/` 或父目录 `vad/`（自动
    发现）；缺 VAD 时自动回退能量分段（仍能切，但静音/噪声/异常音频鲁棒性略弱）；显式
    `-vad-model` 不存在会启动报错；想给系统/TTS 留更多余量可用 `-vad-max-seconds=8`（42 s 峰值约
    2.6 GB 量级，按单段长度推算，未单测；比 10 s 多 1–2 段）；
  - 只在需要时启用后端（`-enable-tts=false` 或 `-enable-asr=false`）；TTS 与 ASR 同进程会叠加内存，
    建议 **拆两个进程/端口**（TTS 一个、ASR 一个），bridge 分别指向；
  - 用 `GOMEMLIMIT`（如 `GOMEMLIMIT=3GiB`）给 Go 软上限；仍建议给容器留余量；
  - 纯 Go 速度在 N150 上预计再慢 2–3 倍，只适合离线/低并发/体验验证；线上继续用 sherpa-onnx/FunASR；
  - `MeloTTS` 模型目录在 N150 已有：`/opt/light-tts/models/vits-melo-tts-zh_en`；
    SenseVoice 需复制本机 sherpa-onnx 格式目录（本次未上传模型）。
- 并发：TTS 与 ASR 各自串行化（模型会话非并发安全；`melotts` 内部按句持锁、`sensevoice` 内部持锁）；
  TTS 流式回调在会话锁内完成写+flush，慢客户端会阻塞后续句子合成。多个并发请求会排队；本服务无队列上限/超时
  （依赖 bridge 的 HTTP 客户端超时：ASR 180 s、TTS 300 s），不建议作为公网服务直接暴露（无鉴权/CORS/TLS）。
- 首次请求延迟 = 模型加载 + 推理：SenseVoice fp32 加载约 1 s、int8 约 0.2–0.35 s；MeloTTS 加载（170 MB
  ONNX + FST/lexicon）；`/health` 不能预热模型，验收前可先 `-preload` 或发一次短请求。
- 服务本身不缓存/不重采样/不混音；ASR 长音频分段在服务内由 `stt/vad` + `LongTranscriber` 完成
  （默认开，`-vad=false` 关闭）；`-listen` 默认 `127.0.0.1:7890`，仅本机 bridge 访问。

### 真实模型烟测（可选、门控、默认 Skip）

```bash
# 仅 ASR 2 s（低内存：int8 ~1.1 GB 峰值）：
VOICE_API_SMOKE=1 VOICE_API_SMOKE_PARTS=asr GOMEMLIMIT=2GiB \
  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  go test ./cmd/voice-api -run TestSmokeRealBackends -v -count=1 -timeout 10m

# 长音频 42 s（仅 asr-long；分段；int8 本机峰值 ~2.96 GB、约 40.6 s；独立进程、GOMEMLIMIT=3GiB）：
VOICE_API_SMOKE=1 VOICE_API_SMOKE_PARTS=asr-long GOMEMLIMIT=3GiB \
  SENSEVOICE_MODEL_DIR=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  go test ./cmd/voice-api -run TestSmokeRealBackends -v -count=1 -timeout 4m

# TTS 极短 "。"（wav 与 stream 各一次；本机约 2 s/句；不要跑 v00/42 s）：
VOICE_API_SMOKE=1 VOICE_API_SMOKE_PARTS=tts,stream GOMEMLIMIT=3GiB \
  MELOTTS_MODEL_DIR=/root/n150/work/tts-model \
  go test ./cmd/voice-api -run TestSmokeRealBackends -v -count=1 -timeout 10m
```

烟测只断言：ASR 2 s `zh.wav`（auto/noitn）→ `开饭时间`；TTS 返回合法 44.1 kHz/单声道/16-bit WAV 且非空；
流式端点响应头精确匹配上述值、体为非空偶数长度 s16le PCM（不是 RIFF）。`asr-long` part（默认不在
parts 中）断言 42 s（3×13.6 s）→ 标准文案 ×3、13.6 s → 标准文案，并记录分段耗时/峰值内存。
**不要**在默认/tts 烟测里跑长文本/`v00`/42 s；`asr-long` 必须独立进程、串行、`GOMEMLIMIT`，不要与其它
大型 TTS（如 simd 实验）或模型测试同时运行。`asr-long` 默认音频 `audios/long_3x13s_42s.wav`、其次
`audios/n150_sample_tts_fp32.wav`，可用 `VOICE_API_SMOKE_LONG_WAV` 指定（42 s/13.6 s）。

本机真实烟测结果（2026-12-24，分进程运行；`GOMEMLIMIT=2GiB`/`3GiB`，未与其它 TTS 并行）：

| 场景 | 结果 | 耗时 | 峰值 RSS |
|---|---|---|---|
| ASR `zh.wav` 前 2.0 s，int8，auto/noitn | PASS `text="开饭时间"` | 3.37 s（含首次加载；RTF 1.69） | 1083 MB |
| **ASR 长音频 42 s（`asr-long`，int8，VAD 分 5 段）** | PASS，3× 标准文案逐字一致 | **40.62 s（RTF 0.967）** | **2958.5 MB**（`GOMEMLIMIT=3GiB`） |
| TTS WAV，输入 `"。"`，默认 speed=1.0/silence_scale=0.2 | PASS，44.1 kHz mono 16-bit，2252 样本（0.051 s） | 2.04 s | 866 MB（与 stream 同进程） |
| TTS stream，输入 `"。"`（同上） | PASS，头完全匹配，4504 字节 s16le | 2.05 s | 同上 |

说明：ASR 3.37 s 偏高于此前 1.89 s 的独立实验，包含懒加载、首次会话分配与 `GOMEMLIMIT` 下 GC；数字随负载波动。
TTS 每次合成受随机噪声影响，音频时长以实际输出为准。

## 单元测试（不加载模型，默认快速）

```bash
cd /root/n150/onnx-purego-interpreter
PATH=/root/n150/.venv-onnx/bin:$PATH go test ./cmd/voice-api/... -count=1 -v
PATH=/root/n150/.venv-onnx/bin:$PATH go vet ./cmd/voice-api/...
PATH=/root/n150/.venv-onnx/bin:$PATH go build ./...
```

覆盖：
- `voicewav`：float32→s16le（clamp/NaN/Inf/字节序）、WAV 编码头字段、16k mono 解码往返、
  非 16k/立体声/8-bit/非 PCM/非 RIFF/缺 fmt/缺 data/截断/奇数 data/额外块与奇数字节对齐/错误信息；
- `server_test.go`：TTS WAV 成功（含 speed/silence_scale 传递、默认值、model/voice 忽略）、全部 400/500/503 分支、
  `ErrNoText`/`ErrInvalidSpeed`/加载失败/禁用、流式成功头/体/每句 flush、流式首句前错误 JSON、中途失败中止连接、
  **bridge 4096 字节读取模式**（首句 ≥4096 与首句 <4096 跨句累积）、ASR 成功（multipart 字段名/`{"text"}`）、
  非 16k/stereo/8-bit/非 PCM/非 WAV/空文件/缺 file/短音频/空音频/非 multipart/禁用/加载失败/推理错误映射、
  `/health`（ok/degraded/405）、未知路径 404、405 `Allow`；
- `config_test.go`：flags 默认/环境变量/显式值/错误（含 `-vad`/`-vad-model`/`-vad-max-seconds`）、启动校验
  （禁用、空目录、缺文件、模型选择 auto/fp32/int8/自定义路径、大小写路径、tokens 缺失、非法语种、
  VAD 段长越界/显式 VAD 模型缺失/`-vad=false` 忽略、只启用一个后端）、懒加载后端的禁用/加载失败缓存与
  `/health` 状态。

## 已知限制 / 风险 / 后续

- **纯 Go 性能**：TTS 句级串行，首段延迟≈首句推理；本机 `"。"` 默认参数约 2.0 s/句（音频仅 0.051 s，短文本 RTF 看似很高），
  长句/多句会按句/音素累加，**未做长文本实测**；ASR 2 s 约 1.6–3.4 s（含加载/GC 波动）、13.6 s 约 13–16 s（4 vCPU）；
  长音频默认分段后本机 int8 42 s 约 40.6 s / 2.98 GB、13.6 s 约 14 s / 2.68 GB（N150 未实测，预计慢 2–3 倍）；
  TTS 长文本仍未实测；线上仍用 FunASR/sherpa-onnx 方案，本服务用于替换验证/离线/低并发。
- **内存**：ASR fp32 整段 2 s 峰值 ~3.9 GB；int8 整段 42 s ~9.78 GB（`-vad=false` 时仍会 OOM）；
  默认分段后 int8 42 s ~2.98 GB、13.6 s ~2.68 GB；与 TTS 同进程会叠加（建议拆进程）；N150 8 GB
  仍需 int8 + 单请求串行/拆进程 + `GOMEMLIMIT`/MemoryMax；本服务尚未在 N150 实测（模型未上传）。
- **流式中途失败不可传达**：响应头/音频已发后无法改 HTTP 状态；本服务中止连接，但 bridge 把 unexpected EOF
  当作正常结束 → 可能收到截断音频。可在 bridge 侧加长度/结束标记或先行校验文本；当前仅日志。
- **bridge 首包 4096 字节语义**：`readFirstPCM` 需要 ≥4096 字节才返回首事件；首句极短会等待后续句/EOF。
- 忽略 `model`/`voice`（单说话人中文 MeloTTS）；`response_format` 仅 wav（`/speech`）与 pcm（`/stream`）；
  不支持 mp3/opus/aac/flac；`/v1/audio/speech` 不返回 pcm（用 `/stream`）。
- ASR 严格 16 kHz mono 16-bit PCM WAV；不重采样/不混音；`model`/`language`/ITN 不按请求覆盖（仅启动 flags）；
  无流式 ASR/时间戳/分段明细（长音频默认内部分段，`-vad=false` 可关；响应仍只有 `{"text"}`）；
  WAV 头需为 PCM tag=1（WAVE_FORMAT_EXTENSIBLE/float WAV 被拒绝并说明原因）。
- 长音频分段限制：模型上下文不跨段，切点 32 ms 帧粒度；边界可能有个别词/标点/空格差异（本机
  13.6 s/42 s 中文 TTS 与整段基线逐字一致）；无重叠；长静音被跳过；纯静音长音频返回空文本；
  不支持返回分段/时间戳；分段后的文本语言由各段自动检测（默认 auto，不做跨段语言约束）。
- 服务无鉴权/CORS/TLS/限流/排队上限/请求超时（依赖 bridge 超时）；仅建议监听回环或可信内网。
- `-listen 127.0.0.1` 默认；N150 上若 bridge 与 voice-api 同机可行；远程访问需自行加反代/鉴权。
- `-enable-tts`/`-enable-asr` 默认都 true 且默认目录来自环境变量；**直接运行不带目录会启动失败**（这是有意的
  清晰报错，避免误以为后端可用）；只跑一个后端请显式禁用另一个。`-preload` 可提前暴露模型文件错误。
- 模型版本/许可：MeloTTS 模型见 `tts/melotts/README.md`；SenseVoice 模型权重为 FunASR Model License；
  本服务不附带模型。
