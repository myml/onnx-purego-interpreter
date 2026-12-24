# stt/vad — 纯 Go 长音频分段（Silero VAD v5 + 能量回退）

本包只做分段：输入 16 kHz 单声道 `[]float32`（约 `[-1,1]`），输出样本下标区间 `[]Segment`
（`[Start, End)`，有序、不重叠、每段 ≤ `MaxSegmentSeconds`）。识别与文本拼接在
`stt/sensevoice` 的 `LongTranscriber`；`cmd/voice-api` 与 `cmd/wyoming-bridge` 的 go ASR 已接入。

设计目标：42 s 音频整段送入纯 Go SenseVoice 约 9.7 GB 峰值 RSS（N150 8 GB 必 OOM）；切成 ≤10 s
后单段 int8 峰值约 2.7–3.0 GB（见 `stt/sensevoice/PERF.md`），内存不再随总时长线性增长到整段。

## 用法

```go
cfg := vad.DefaultConfig()
cfg.VADModelPath = vad.DiscoverModelPath(sensevoiceDir) // 找不到则 "" → 能量分段
seg, err := vad.NewSegmenter(cfg)
if err != nil { ... }
defer ... // 无 Close；模型随 GC 释放
info := seg.Info() // Mode: "silero+energy" / "energy-fallback" / "disabled"
segs, err := seg.Split(pcm) // 可重复调用；内部互斥串行化 VAD
```

配合识别（推荐直接用 `stt/sensevoice`）：

```go
rec, _ := sensevoice.New(modelDir, sensevoice.Options{Model: "int8", Language: "auto", ITN: false})
long, _ := sensevoice.NewLongTranscriber(rec, cfg)
res, err := long.Transcribe(pcm) // res.Text / res.Segments / res.Segmented
```

`Segmenter` 可复用：VAD 模型只在 `NewSegmenter` 加载一次；`Split` 长音频时每次调用从全零
state/context 开始（独立音频流）。

## 配置（`Config` / `DefaultConfig()`）

| 字段 | 默认 | 说明 |
|---|---:|---|
| `Disabled` | false | true=关闭分段：`Split` 恒返回整段 `[0,len)`（即使超过最大段长；调用方需自行承担长音频内存） |
| `MaxSegmentSeconds` | 10.0 | 单段上限（允许 2–15）；**短音频（len ≤ 该值）原样单段**，不跑 VAD、不裁静音 |
| `VADModelPath` | "" | Silero VAD v5 ONNX 路径；空=仅能量分段；加载/推理失败默认回退能量 |
| `VADThreshold` | 0.5 | Silero 语音概率阈值 (0,1) |
| `MergeGapSeconds` | 1.0 | 相邻活动帧之间停顿 ≤ 该值则合并为同一语音岛；更长静音断开并跳过（不送 ASR） |
| `PadSeconds` | 0.25 | 语音岛前后保留余量，防切掉轻声首尾 |
| `SearchWindowSeconds` | 2.0 | 切分长岛时在目标切点 ±该值/2 内搜索最低概率/能量帧 |
| `MinSegmentSeconds` | 1.0 | 切分长岛时单段最小长度（仅约束切点搜索范围） |
| `EnergyRelThreshold` | 0.20 | 能量回退阈值系数：`thr = max(EnergyAbsFloor, rel * p90(rms))` |
| `EnergyAbsFloor` | 0.0005 | 能量回退绝对下限（≈数字静音/量化噪声之上） |
| `StrictVAD` | false | true 时指定 VAD 模型加载/推理失败直接报错；false 回退能量并记录 `Info().VADError` |

零值字段使用默认值；非法值（如 `MaxSegmentSeconds=1/16`、阈值越界、`MinSegmentSeconds>=Max`、
`StrictVAD` 且无路径）在 `NewSegmenter` 返回错误。默认 `SearchWindowSeconds` 大于
`MinSegmentSeconds` 时切点范围会被约束到 `[cur+min, cur+max]` 与"剩余仍可被 n-1 段容纳"的区间。

## 分段算法（A+B）

1. **Silero 概率（A）**：按 512 样本/帧（32 ms）推理；`prob > VADThreshold` 为活动帧；
   分数 = `prob + 0.05 * rms/maxRms`（低概率优先，能量作次级）。
2. **能量回退（B）**：VAD 未配置/加载失败/推理失败，或 Silero 全判静音但波形有显著能量
   （`maxRms > EnergyAbsFloor`）时，用自适应 RMS 阈值判定活动帧；分数 = `rms/maxRms`。
3. 相邻活动帧之间的静音帧数 ≤ `mergeGapFrames` 时合并为一个语音岛；长静音断开（不送入 ASR）。
4. 语音岛前后加 `PadSeconds`、夹到 `[0,len)`、避免与上一段重叠。
5. 语音岛 > `MaxSegmentSeconds` 时均衡切分：`n = ceil(remaining/max)`、目标 `remaining/n`；
   在 `[target-search/2, target+search/2]` 内（并满足 min/max/剩余可容纳约束）选分数最低的
   **帧边界**（32 ms 粒度）作为切点；循环直到剩余 ≤ max。无重叠。
6. 纯静音长音频（无活动帧）返回 0 段（`Split` 返回 nil, nil）；调用方（`LongTranscriber`）据此
   跳过 ASR 返回空文本。

不保证覆盖整段音频：长静音被跳过；只识别语音岛+padding。短音频/Disabled 时返回 `[0,len)`，
不裁剪、不跑 VAD（保持 2 s 等既有行为完全不变）。

## Silero VAD v5 调用协议（重要）

模型：`silero_vad.onnx`（v5，2.2 MB；输入 `input/state/sr`，输出 `output/stateN`；顶层
`Constant/Equal/If`，16k/8k 子图在 `If` 内）。16 kHz 分支必须按 sherpa-onnx `RunV5` 调用：

- `input` float32 `[1, 576]` = 上一帧尾部 64 样本（context/overlap）+ 当前 512 新样本；
  每帧后 context = 当前 576 输入的最后 64 样本。**只喂 512 样本会得到近乎恒低的概率**。
- `state` float32 `[2, 1, 128]`，初始全 0；每帧用输出 `stateN` 替换（拷贝，输出可能复用 arena）。
- `sr` **int64 标量** 16000（`tensor.NewDenseScalar[int64](16000)`）。
  - ORT 也接受 shape `[1]`；但本仓库解释器对 `shape [1]` 与标量的 `Equal` 广播结果不同，会选错
    分支（概率≈0）。用标量后与 ORT 1.32 CPU 逐帧一致（测试 golden：`zh.wav` 前 4 帧
    0.019246 / 0.020098 / 0.004632 / 0.004984；13.6 s 首帧 0.930689；静音首帧 0.010820）。
- 每帧推进 512 样本（32 ms）；最后一帧不足补零；输出 `output[1,1]` 概率。模型不做重采样/混音。
- 本包用 `onnx.NewSessionWithOptions` 加载；2.2 MB 模型加载很快，推理约 0.6 ms/帧量级
  （本机 5.59 s 174 帧约 0.11 s、13.6 s 425 帧约 0.25 s；独立探针堆约 10 MB）。

## 自动发现 VAD 模型

`DiscoverModelPath(sensevoiceDir)` 依次检查：

1. `<dir>/vad/silero_vad.onnx`
2. `<dir>/silero_vad.onnx`
3. `<父目录>/vad/silero_vad.onnx`
4. `<父目录>/silero_vad.onnx`

本机布局：`sensevoiceDir=$LOCAL_WORK/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`，
VAD 位于父目录 `.../sensevoice/vad/silero_vad.onnx`。模型文件不在本仓库（2.2 MB，N150 需复制）。

## 测试

```bash
cd $LOCAL_REPO
# 全部（真实 Silero 测试在模型/zh.wav 缺失时自动 Skip；本机约 1 s）
go test ./stt/vad -v -count=1
```

覆盖：配置校验/回退；`DiscoverModelPath` 目录布局；短音频（2 s、10 s）单段、10 s+1 样本切分；
`Disabled` 长音频单段；空音频；能量分段语音岛/跳过静音；低能量凹陷切点；纯静音 0 段；
`splitRun` 不变量（10 s+1/13.6/22/25/42 s：段数=ceil(n/max)、连续覆盖、≤max、低分帧被选）；
`activeRuns` 间隔合并；真实 Silero：协议 golden 对照 ORT、真实语音岛裁剪、3×zh 长音频多段、
长静音 0 段、纯音/噪声能量回退。

真实音频测试的门控见 `stt/sensevoice` 的 `TestLongAudioReal`、`cmd/voice-api` 的 `asr-long`、
`cmd/wyoming-bridge` 的 `TestGoASRLongSmoke`；**只跑 int8，不要跑 fp32 42 s 整段**，串行、
`GOMEMLIMIT=3GiB`。

## 限制与风险

- 分段识别上下文不跨段；切点在 32 ms 帧边界/搜索窗内的低概率帧，可能在词中切分导致边界字词/
  标点/空格差异；无 overlap（不产生重复文本，也没有重叠上下文）；长静音被跳过（不返回静音段）。
- VAD 仅支持 16 kHz v5 模型；对纯音/异常音频可能判非语音，全无语音但非静音时回退能量；
  极低信噪比/远场可能漏检（可调阈值/回退或 `Disabled=true` 兜底）。
- `StrictVAD=false` 时 VAD 加载/推理失败静默回退能量（`Info().VADError` 可见，服务日志会打印）；
  自动发现找不到 VAD 时 `VADModelPath=""`，Mode=`energy-fallback`，不会报错。
- 分段器不做重采样/混音/多声道；输入必须是 16 kHz 单声道 float32；不处理流式增量（一次给完整
  PCM；42 s float32 约 2.7 MB，分段额外内存很小）。
- 默认 `MaxSegmentSeconds=10`；N150 若与 TTS 同机可设 8 s 留余量；>10–15 s 不建议（内存随段长
  线性上升；15 s int8 预计接近 4 GB）。`MaxSegmentSeconds=10` 的 42 s 分段峰值 ~2.98 GB（int8），
  恰好低于 3 GB；`GOMEMLIMIT` 是软限制，部署仍需 MemoryHigh/MemoryMax 兜底。
- VAD 模型许可证：Silero VAD 为 MIT；模型文件由使用方自行获取/部署（本仓库不包含模型权重）。

## 在线流式 VAD（`Stream`）

`NewStream(cfg)` 提供跨多次 `Process(samples)` 的在线分段，维护 Silero VAD 的 LSTM state/context，返回相对整个流的绝对样本下标：

- 活动帧连续出现后开始段；静音达到 `MergeGapSeconds`（默认 1s）或段长达到 `MaxSegmentSeconds`（默认 10s）时吐段；
- 末尾不足一帧用 `Flush()` 处理；
- Silero 加载/推理失败按非 Strict 语义回退能量；此外在 VAD 判静音但每帧 RMS ≥ `max(0.005, 4*EnergyAbsFloor)` 连续 4 帧时用能量覆盖，避免低音量漏检；
- 段前 pre-roll 与段尾 padding 使用 `PadSeconds`，保证不重叠、下标有序；
- 原有 `Segmenter.Split`（离线整段）行为不变；`Stream` 供 `cmd/wyoming-bridge` 的 `/api/asr/stream` 会话使用。
