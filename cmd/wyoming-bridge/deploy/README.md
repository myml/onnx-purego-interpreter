# N150 部署清单（非生产预览已完成；未切生产）

本目录是 `cmd/wyoming-bridge` 的 **N150 落地准备材料**：systemd 示例、Go 构建/并排安装说明、
模型目录规划、并行验证/切换/回滚步骤。

> **2026-12-24 状态**：已执行**非生产预览**（备用端口 11300/17860 + 独立 settings），
> 上传二进制/int8 模型/VAD 到新目录，实测后已停止预览进程；**未改生产 `/root/n150/wyoming-bridge`、
> 生产 unit/端口/settings，未切生产**。预览结果见 §5.1。生产切换前仍需评估性能/验收。

## 1. N150 只读核查事实（2026-12-24，供决策）

- 主机：`speech-test`（4 核 Intel N150，AVX2/FMA，无 AVX512）；内存 **8192MB**（约 6721MB
  available，2GB swap）；根分区仅 **3.5G 可用**。
- Go：只有 **go1.24.4**（`/usr/bin/go`），没有其它 Go；本 fork `go.mod` 要求 Go 1.26+
  （`go 1.26.1`），**不能**用系统 Go 构建。
- 现有桥：`wyoming-bridge.service`，二进制
  `/opt/light-tts/wyoming-bridge/wyoming-bridge`，参数：
  `-listen 0.0.0.0:10300 -ui-listen 0.0.0.0:7860 -asr-url http://127.0.0.1:8001/v1/audio/transcriptions -asr-model sensevoice -tts-url http://127.0.0.1:7861/v1/audio/speech -tts-model melotts -tts-voice zh_CN -settings-file /var/lib/wyoming-bridge/settings.json`
- 现网 ASR：`/opt/asr/bin/funasr-server --model sensevoice --device cpu`（`funasr-openai.service`，
  `127.0.0.1:8001`，RSS 约 1.2GB）；现网 TTS：`melo-tts-api.service`
  （`/opt/light-tts/melo-tts-api/app.py`，`127.0.0.1:7861`）。
- TTS 模型：`/opt/light-tts/models/vits-melo-tts-zh_en` **已有**，可直接复用。
- ASR 模型：N150 **没有** sherpa-onnx SenseVoice ONNX 模型；纯 Go ASR 需从开发机上传
  `model.int8.onnx` + `tokens.txt`（约 **240MB**），放到 `/opt/asr-go/models/sensevoice`。
- 根分区 3.5G：上传 int8 模型（239,233,841B）后仍约 3.2G 余量；**不要**上传 fp32 895MB
  模型或整份 Go 模块缓存；建议在开发机交叉编译，只上传二进制 + int8 ASR 模型 + 本 deploy 文档。
- 当前 Go 1.24.4、/usr/bin/go 与 Python 服务保持不动；纯 Go 预览用独立二进制/独立 unit。

## 2. 目标布局

```text
/opt/light-tts/wyoming-bridge-purego/
  wyoming-bridge                 # 新二进制（默认 HTTP 或纯 Go 均可；-h 可看 flags）
  deploy/{README.md,*.service,*.sha256}
/opt/asr-go/models/sensevoice/
  model.int8.onnx               # 必需（-asr-model=int8）
  tokens.txt                    # 必需
  test_wavs/zh.wav              # 可选，仅烟测
/opt/light-tts/models/vits-melo-tts-zh_en/   # 已有，只读复用；不要覆盖
/etc/systemd/system/wyoming-bridge.service   # 切换时才替换；先备份
/var/lib/wyoming-bridge/settings.json        # 原 settings 继续用（格式不变）
/var/lib/wyoming-bridge/settings-go-preview.json  # 预览单独用，不污染生产
```

- 生产旧二进制/旧目录 `/opt/light-tts/wyoming-bridge/` **不要覆盖**，留作回滚。
- 预览已创建 `/opt/asr-go/models/sensevoice`（int8+tokens+VAD+测试 WAV）与 `/opt/light-tts/wyoming-bridge-purego`（default/simd 二进制 + deploy 文档）；**旧生产目录未动**。预览进程已停止，预览端口已释放。

## 3. 构建（优先在开发机交叉编译，不占 N150 磁盘）

开发机（Go 1.26.8；fork 根目录）：

```bash
cd /root/n150/onnx-purego-interpreter

# 默认构建（im2col+GEMM，无 SIMD 依赖；N150 保底）
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath \
  -o /tmp/wyoming-bridge-default ./cmd/wyoming-bridge

# AVX2 SIMD 构建（N150 支持 avx2/fma；需 Go 1.26+ 的 simd experiment）
GOEXPERIMENT=simd CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath \
  -o /tmp/wyoming-bridge-simd ./cmd/wyoming-bridge

file /tmp/wyoming-bridge-default /tmp/wyoming-bridge-simd
sha256sum /tmp/wyoming-bridge-default /tmp/wyoming-bridge-simd
```

- 默认/SIMD 二进制都支持本次新增 flags；`//go:embed` 已把 `web/index.html` 编入，运行时不
  依赖工作目录/网页文件。
- **先部署默认构建**验证；SIMD 版作为候选，需在 N150 上验证不会 SIGILL、性能确有收益后再替换。
  若 N150 上 SIMD 启动失败，直接保留默认构建（默认构建仍有 im2col+GEMM 优化）。
- `GOEXPERIMENT=simd` 是构建期开关；运行时不需设置。N150 无 AVX512，因此只应使用 AVX2 路径；
  Go 1.26 archsimd 的 256-bit 路径与本题目标一致（见 `work/simd-design.md`）。

### 若必须在 N150 上构建（并排安装 Go 1.26.8，不覆盖系统 Go）

N150 磁盘仅 3.5G，优先用上面的交叉编译。确需本机构建时：

```bash
# 1) 下载到临时目录（不要动 /usr/bin/go 或 /usr/local/go 现有安装）
cd /tmp
curl -fsSLO https://go.dev/dl/go1.26.8.linux-amd64.tar.gz
# 用 go.dev/dl 的 SHA256 校验（或从 https://go.dev/dl/?mode=json 提取）
sha256sum go1.26.8.linux-amd64.tar.gz

# 2) 解压到独立目录 /opt/go1.26.8（不覆盖 /usr/bin/go）
install -d -m 0755 /opt/go1.26.8
tar -C /opt/go1.26.8 --strip-components=1 -xzf go1.26.8.linux-amd64.tar.gz
/opt/go1.26.8/bin/go version
rm -f /tmp/go1.26.8.linux-amd64.tar.gz

# 3) 只在当前命令用新 Go；源码放临时目录，构建后清理
export PATH=/opt/go1.26.8/bin:$PATH
cd /tmp && git clone <fork-url> onnx-purego-interpreter   # 或 scp 源码
cd onnx-purego-interpreter
GOMODCACHE=/tmp/gomodcache go build -trimpath -o /tmp/wyoming-bridge ./cmd/wyoming-bridge
# 若要 SIMD：GOEXPERIMENT=simd GOMODCACHE=/tmp/gomodcache go build ...
rm -rf /tmp/onnx-purego-interpreter /tmp/gomodcache /opt/go1.26.8
```

- 不要把 `/opt/go1.26.8/bin` 永久放到系统 PATH 前部，不要 `update-alternatives` 覆盖
  `/usr/bin/go`；构建完成即可删除工具链/源码缓存，磁盘紧张时优先清 `/tmp`、`GOMODCACHE`。
- Go 1.26.8 与系统 Go 1.24.4 可并排；若 N150 上已有服务依赖 1.24.4，不要替换。

## 4. 模型目录规划

### 4.1 MeloTTS（复用现有，不修改）

目录：`/opt/light-tts/models/vits-melo-tts-zh_en`。纯 Go TTS 只需要下列文件；`model.int8.onnx`
与 `dict/` 不用（**不要删除/覆盖已有文件**，只读使用）：

| 文件 | 大小（本机同内容） | SHA256 |
|---|---:|---|
| `model.onnx` | 170,429,550B | `bf30582e…0e4ad86d` |
| `lexicon.txt` | 6,837,671B | `7236884b…fee528` |
| `tokens.txt` | 655B | `d18664a7…b4369d` |
| `date.fst` | 59,154B | `eb8aa079…680e718` |
| `number.fst` | 64,482B | `743f4021…a8bd5bd` |
| `phone.fst` | 88,630B | `1ac2b6fa…f2f8d7` |
| `new_heteronym.fst` | 21,974B | `ca14b212…eaa4e29` |

完整校验值见 `deploy/tts-models.sha256`。N150 上可执行：

```bash
# 开发机
scp cmd/wyoming-bridge/deploy/tts-models.sha256 root@192.168.0.111:/tmp/tts-models.sha256
# N150
cd /opt/light-tts/models/vits-melo-tts-zh_en
sha256sum -c /tmp/tts-models.sha256
```

### 4.2 SenseVoice（新增上传；只传 int8）

来源（本机）：`/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/`
（fp32 与 int8 同目录；来源为 sherpa-onnx release 2024-07-17，模型文件 SHA 与 HuggingFace LFS
oid 一致，见 `work/models/sensevoice/SHA256SUMS`）。

目标：`/opt/asr-go/models/sensevoice/`。`-asr-model=int8` 只加载 `model.int8.onnx`，**不需要**
fp32 `model.onnx`（937,617,178B）和 fp16；只上传：

| 文件 | 大小 | SHA256 | 必需 |
|---|---:|---|---|
| `model.int8.onnx` | 239,233,841B | `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51` | 是 |
| `tokens.txt` | 315,894B | `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc` | 是 |
| `test_wavs/zh.wav` | 178,988B | — | 否（烟测用） |

完整校验值见 `deploy/asr-models.sha256`。上传示例（在开发机执行；本次未执行）：

```bash
SRC=/root/n150/work/models/sensevoice/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
ssh root@192.168.0.111 'install -d -m 0755 /opt/asr-go/models/sensevoice/test_wavs /opt/asr-go/models/sensevoice/vad'
scp "$SRC/model.int8.onnx" "$SRC/tokens.txt" root@192.168.0.111:/opt/asr-go/models/sensevoice/
scp "$SRC/test_wavs/zh.wav" root@192.168.0.111:/opt/asr-go/models/sensevoice/test_wavs/
scp /root/n150/work/models/sensevoice/vad/silero_vad.onnx root@192.168.0.111:/opt/asr-go/models/sensevoice/vad/
scp cmd/wyoming-bridge/deploy/asr-models.sha256 root@192.168.0.111:/tmp/asr-models.sha256
# 在 N150 校验（在目标目录执行，清单内是相对文件名）
ssh root@192.168.0.111 'cd /opt/asr-go/models/sensevoice && sha256sum -c /tmp/asr-models.sha256'
```

权限/只读：

```bash
# 示例：model 属主 root、文件 0644、目录 0755；服务若用非 root 用户需保证可读。
chown -R root:root /opt/asr-go/models/sensevoice
chmod 0755 /opt/asr-go/models/sensevoice /opt/asr-go/models/sensevoice/test_wavs /opt/asr-go/models/sensevoice/vad
chmod 0644 /opt/asr-go/models/sensevoice/model.int8.onnx \
           /opt/asr-go/models/sensevoice/tokens.txt \
           /opt/asr-go/models/sensevoice/vad/silero_vad.onnx \
           /opt/asr-go/models/sensevoice/test_wavs/zh.wav
```

- 纯 Go ASR **已内置 VAD/分段**：`stt/vad` 使用 Silero VAD v5（`vad/silero_vad.onnx`，2.2MB，MIT），默认把长音频切成 ≤10s 段；模型缺失/加载失败时自动回退能量分段（`-vad=false` 可关闭）。short（≤10s）音频不跑 VAD、原样单段，行为不变。N150 预览请上传 `vad/silero_vad.onnx`（不传也能工作但走能量回退）。
- 磁盘：int8 模型 + tokens + VAD ≈ 239.7MB；加二进制/deploy 文档 < 300MB；3.5G 余量足够，但不要
  上传 fp32 895MB 或整份源码/模块缓存。

## 5. 本机双 go 联合烟测（已做，2026-12-24；非 N150）

同一 `cmd/wyoming-bridge` 进程同时启用 `-tts-backend=go -asr-backend=go -asr-model=int8`，
本机 `GOMEMLIMIT=3GiB`，串行、仅 `"。"` 与 2s `zh.wav`，未跑 v00/长音频：

| 场景 | 结果 | 峰值 RSS |
|---|---|---|
| Go 测试 `TestGoBothSmoke`（`BRIDGE_GO_BOTH_SMOKE=1`） | 加载 0.65s；TTS 整段 1.48s（11264 样本）；TTS 流式 1.47s（2252 样本）；ASR 2.07s；第二次 ASR 2.06s | **2314.4MB**（测试进程 VmHWM） |
| 二进制 + Web API（loopback 18304/17864，`PATH=/nonexistent`） | `/api/tts` 1.46s / 4548B WAV（2252 帧）；`/api/tts/stream` 1.45s / 4504B raw PCM（头 44100/16-bit/mono）；`/api/asr` 1.93s → `开饭时间` | **1,991,176kB ≈ 1.9GB**（VmHWM，整进程） |

- 两次验证都先加载两个模型再串行调用；ASR 第二次仍正常，未发现初始化顺序/并发问题（bridge 与
  `stt/sensevoice`、`tts/melotts` 内部均串行化 Session）。
- 本机是 AMD Zen5，N150 是 4×Gracemont；N150 的实测见 §5.1。
- 参考（第六阶段最新值）：本机单 TTS `"。"` SIMD 200ms min / 217ms 中位（默认 1.01–1.15s）；v00 SIMD 541ms min / 560ms 中位（默认 3.82–4.00s）；ASR int8 SIMD 2s 0.354/0.364s、13.6s 整段 1.911s（默认 2s 0.605/0.612s、13.6s 3.437s；见 `tts/melotts/README.md` 与 `stt/sensevoice/PERF.md`）。上表联合烟测采集于 VAD/ConvTranspose 与后续优化之前的阶段，耗时偏保守。

### 5.1 N150 非生产预览实测（第六阶段，新二进制；已完成，2026-12-24）

环境：N150 `speech-test`（4 核 Intel N150，AVX2/FMA），新 SIMD 二进制
`/opt/light-tts/wyoming-bridge-purego/wyoming-bridge-simd`（SHA256 `2c1af85b…d7142`；
同轮默认二进制 `4d9e754c…0523`，本轮未单独实测），双 go 后端、int8 ASR、Silero VAD、
`GOMEMLIMIT=3GiB GOMAXPROCS=4`；监听 `127.0.0.1:11300` / `127.0.0.1:17860`，
独立预览 settings。现网 `10300/7860`、`funasr-openai.service`、`melo-tts-api.service`、
`wyoming-bridge.service` 与生产 settings 全程未动；预览已停止、`11300/17860` 已释放；**未切生产**。
测试为串行、无其它重负载；用 raw-socket Python 按 Wyoming 协议逐事件验证（重跑同一完整全链路脚本）。
**上一版二进制**（SIMD `8d7ec91d…9132a`、default `0c5af709…c1775c`）的并发/默认/混合测试见下节，
明确标注为上一版；本轮新二进制未重复这些测试。

#### 完整 Wyoming 协议验证（第六阶段，新二进制；保留逐事件结果）

| 事件/用例 | 收到的 Wyoming 事件 | 音频/文本结果 | 耗时 |
|---|---|---|---:|
| `describe` | `info`（version 1.12.0；tts=`MeloTTS`，asr=`FunASR`） | — | — |
| `ping` (`text=n150-preview`) | `pong`（text 原样） | — | — |
| TTS `synthesize` `"。"` | `audio-start` → **2× `audio-chunk`** → `audio-stop`（4 事件） | 4504B PCM / 2252 样本 / 0.051s；rate=44100,width=2,channels=1 | 总 **0.522s** |
| TTS `synthesize` `你好世界。`（v00） | `audio-start` → **22× `audio-chunk`** → `audio-stop`（24 事件） | 90112B PCM / 45056 样本 / 1.022s；44100/2/1 | 总 **1.915s** |
| TTS 流式输入：`synthesize-start` → 2× `synthesize-chunk`（“你好”“世界。”）→ `synthesize`（空文本）→ `synthesize-stop` | `audio-start` → **22× `audio-chunk`** → `audio-stop` → `synthesize-stopped`（25 事件） | 90112B / 45056 样本 / 1.022s；44100/2/1 | 总 **2.314s**（22 chunks/90112B，`synthesize-stopped` 正常） |
| ASR 2s：`transcribe` → `audio-start` → **16× `audio-chunk`** → `audio-stop` | `transcript` = `开饭时间` | 32000 帧 / 2.00s / 64000B | **1.068s**（RTF **0.534**） |
| ASR 13.6s（VAD 分段） | `transcript` = 66 字标准文案（逐字一致） | 217600 帧 / 13.60s / 435200B / 107 chunks | **6.757s**（RTF **0.497**） |
| ASR 42s（VAD 分段；3×13.6s 样本） | `transcript` = 198 字（3× 标准文案，逐字一致） | 672000 帧 / 42.00s / 1,344,000B / 329 chunks | **21.103s**（RTF **0.502**） |

- 42s 测试音频从开发机上传到 `/opt/asr-go/models/sensevoice/test_wavs/long_3x13s_42s.wav`
  （1.3MB，SHA256 `acd39318…41b3152`；与开发机 `work/models/sensevoice/audios/long_3x13s_42s.wav`
  相同）；保留用于后续复测。13.6s/2s 为原有 `zh_13_6s.wav`/`zh_2s.wav`。
- 2s/13.6s/42s 文本分别全匹配（42s 3× 标准文案逐字一致），**FAILURES 0**；事件序列、`audio-start`
  格式字段、多个 `audio-chunk` 的 raw PCM 字节数、`audio-stop`、流式输入的 `synthesize-stopped`、
  ASR `transcript` 均符合预期。直接 `synthesize` 不发送 `synthesize-stopped`、流式输入结束才发送，
  是原 bridge 协议设计（不是 bug）。
- 峰值 RSS：TTS v00 后 **1.992GB**、流式后 **2.387GB**、13.6s 后 **3.120GB**、42s 后 **3.409GB**；
  无 OOM；停止后生产 HTTP 200 / 服务 active。
- 相对本机（4 vCPU 开发机），N150 慢约 **2.6–3.5x**：TTS v00 0.54s→1.915s（~3.5x）、短句
  0.20s→0.522s（~2.6x）、ASR 2s 0.354s→1.068s（~3.0x）、13.6s 1.911s→6.757s（~3.5x）。
  **与之前 2.4–2.6x 不同，因本机 tap/SIMD 收益更大，如实记录。**
- **结论：ASR 在 N150 已达到实时（RTF≈0.50）；TTS v00 约 1.915s / 1.022s 音频（RTF≈1.87），
  仍约 1.9x 实时，短句 0.522s；TTS 仍是切生产的主要门槛；生产仍为 HTTP 后端，未切生产。**
- **未验证**：新默认二进制 N150 实测（`4d9e754c…`）、新二进制并发/混合（上一版已测，见下节）、
  生产切换/回滚演练、完整单二进制非 WAV 上传（fp32 长音频分段亦未验证）。
- 清理/生产确认：预览已停止、`11300/17860` 已释放；生产 `10300/7860`、三服务与生产 settings
  全程未动（未切生产）；预览产物保留在新目录供复测。

#### 上一版二进制的就绪/并发/默认/混合验证（非生产，已清理；不是本轮新二进制）

**以下测试使用上一版预览二进制**：SIMD `8d7ec91d…9132a`、default `0c5af709…c1775c`；
**不是本轮新二进制** `2c1af85b…d7142` / `4d9e754c…0523`。保留作为上一版就绪/并发/混合参考；
本轮新二进制只做了上面的完整 Wyoming 全链路验证，未重复这些测试。同预览端口/settings、
`GOMEMLIMIT=3GiB GOMAXPROCS=4`，双 go/int8/VAD；0.2s 采样监控 VmHWM 与 `MemAvailable`
（<1GB 立即停止，实际最低 4.74GB，未触发）。完整记录见
`/root/n150/work/n150-concurrency-results.md`。

| 场景 | 请求/结果 | 峰值 / 最低 available |
|---|---|---|
| SIMD 并发 2 TTS + 2 ASR | 同时：TTS 短句 **1.314s**（2252 帧）；TTS v00 `/api/tts/stream` **5.281s**（90112B）；ASR 2s #1 **5.652s**、#2 **2.639s**（均 `开饭时间`）；墙钟 **5.657s** | VmHWM **2397.2MB**；最低 avail **5379.8MB** |
| SIMD 42s ASR + 短 TTS | 同时：ASR 42s **27.721s**，198 字 = 3× 标准文案逐字一致；TTS 短句 **1.088s**（2252 帧）；墙钟 **27.726s** | VmHWM **3035.7MB**；最低 avail **4739.4MB** |
| 默认构建（无 SIMD，顺序） | TTS 短句 **2.056s**（2252 帧）；ASR 2s **1.584s**（`开饭时间`）；TTS v00 **8.556s**（45056 帧 / 90156B） | VmHWM **2393.9MB**；最低 avail **5386.6MB** |
| 混合 go TTS + http ASR | TTS 短句 0.661–0.680s（2252 帧）；ASR 2s 0.354–1.397s；FunASR 文本 **`开放时间`** | VmHWM **865.7MB**；最低 avail **6265.9MB** |
| 混合 http TTS + go ASR | TTS 短句 0.795s（2252 帧）；ASR 2s 2.371s（`开饭时间`） | VmHWM **1087MB**；最低 avail **5912.7MB** |

- 所有请求 200，无 OOM/重启/danger；未发现 bridge 协议、锁或初始化 bug。TTS/ASR 各自串行、
  两者可并行；混合 2 TTS + 2 ASR 时 CPU 竞争使 v00 stream 与首个 ASR 分别拉长到 5.28s/5.65s。
- **重要文本差异**：同一个 2s `zh_2s.wav`，现网 FunASR HTTP 返回 **`开放时间`**，纯 Go int8
  返回 **`开饭时间`**（2s 截断边界/后端解码差异，非协议 bug）。混合/回滚 ASR 时文本会变化，
  切 ASR 前必须做生产语料 CER/WER/关键词回归。
- 默认构建无 SIMD 正确（TTS/ASR 文本与帧数/WAV 均符合），但 TTS 明显慢于 SIMD（上一版：
  短句 2.056s vs 0.565s；v00 8.556s vs 1.980s）；可作 SIMD 不兼容时的回退候选，不适合实时 TTS。
- 混合后端两个方向均可用且内存低（0.87–1.09GB vs 双 go 2.4–3.0GB）；但 ASR HTTP 与 go 的
  2s 文本差异、TTS 性能仍限制直接切生产。
- 未测试：多路 42s、42s + v00、与其它 Python 重负载并发、生产切换/回滚演练。
- 清理/生产：每轮 kill 实际预览 PID（2943/3006/3060/3142），`11300/17860` 关闭；生产 PID
  98/90/91 未变，三服务 active；生产 `/` 200（53020B）、`/api/settings` 200；生产 settings
  SHA256 仍为 `6a4674c3…0fcca1684`；无 OOM；未创建/修改 unit，未切生产。

## 6. 部署与生效步骤（计划）

> 前提：先完成 §7 验收；N150 非生产预览已完成（ASR 已实时 RTF≈0.50、TTS v00 仍约 1.9x 实时），但 TTS
> 仍是切生产的主要门槛，**暂不切生产**；仅在验收通过并完成生产切换/回滚演练后才切。

### Step 0：备份/记录（只读，不改服务）

```bash
ssh root@192.168.0.111 '
  mkdir -p /root/wyoming-bridge-backup &&
  systemctl cat wyoming-bridge.service > /root/wyoming-bridge-backup/wyoming-bridge.service &&
  cp -a /var/lib/wyoming-bridge/settings.json /root/wyoming-bridge-backup/settings.json &&
  sha256sum /opt/light-tts/wyoming-bridge/wyoming-bridge > /root/wyoming-bridge-backup/old-binary.sha256 &&
  systemctl status melo-tts-api.service funasr-openai.service --no-pager | head -40
'
```
记录旧 binary sha、unit 内容、settings、Python 服务状态。`/root` 分区很小，备份只含文本（不要
复制模型/大文件）。

### Step 1：上传二进制 + 模型 + deploy 文档（不动生产）

```bash
# 开发机
cd /root/n150/onnx-purego-interpreter
go build -trimpath -o /tmp/wyoming-bridge-default ./cmd/wyoming-bridge
ssh root@192.168.0.111 'install -d -m 0755 /tmp/wb-deploy'
scp /tmp/wyoming-bridge-default root@192.168.0.111:/tmp/wyoming-bridge-new
scp cmd/wyoming-bridge/deploy/* root@192.168.0.111:/tmp/wb-deploy/
ssh root@192.168.0.111 '
  install -d -m 0755 /opt/light-tts/wyoming-bridge-purego/deploy
  install -m 0755 /tmp/wyoming-bridge-new /opt/light-tts/wyoming-bridge-purego/wyoming-bridge
  install -m 0644 /tmp/wb-deploy/* /opt/light-tts/wyoming-bridge-purego/deploy/
  sha256sum /opt/light-tts/wyoming-bridge-purego/wyoming-bridge
'
```
再按 §4 上传 int8 模型/校验。旧 `/opt/light-tts/wyoming-bridge/` 保持不动。

### Step 2：N150 只读/前台验证（不切服务）

```bash
ssh root@192.168.0.111 '
  GOMEMLIMIT=3GiB /opt/light-tts/wyoming-bridge-purego/wyoming-bridge \
    -tts-backend=go -asr-backend=go -asr-model=int8 \
    -melotts-dir=/opt/light-tts/models/vits-melo-tts-zh_en \
    -sensevoice-dir=/opt/asr-go/models/sensevoice \
    -listen 127.0.0.1:11300 -ui-listen 127.0.0.1:17860 \
    -settings-file=/var/lib/wyoming-bridge/settings-go-preview.json
'
```
另开终端（SSH 隧道）验证 UI：`/api/tts`（`"。"`）、`/api/tts/stream`、`/api/asr`（2s 16k WAV）。
监控 `ps -o rss`/`/proc/<pid>/status` 与 `dmesg | tail`；同时观察现网 Python 服务是否仍健康。
若内存紧张，先只开 `-tts-backend=go -asr-backend=http` 或 `-tts-backend=http -asr-backend=go`
（单后端）逐项验证；不要与其它模型测试/长音频并发。

### Step 3：备用端口 systemd 预览（生产不变）

```bash
scp cmd/wyoming-bridge/deploy/wyoming-bridge-go-preview.service root@192.168.0.111:/etc/systemd/system/
ssh root@192.168.0.111 '
  systemctl daemon-reload
  systemctl enable --now wyoming-bridge-go-preview.service
  systemctl status wyoming-bridge-go-preview.service --no-pager
'
# 通过 SSH 隧道使用 UI：ssh -L 17860:127.0.0.1:17860 root@192.168.0.111
```
- 预览只监听 loopback `11300/17860`，使用单独的 `settings-go-preview.json`，不触碰生产
  `10300/7860` 与生产 settings；Wyoming 客户端可临时指向 `127.0.0.1:11300`。
- 结束预览：`systemctl disable --now wyoming-bridge-go-preview.service`。

### Step 4：生产切换（仅在 N150 验收通过后）

```bash
ssh root@192.168.0.111 '
  cd /root/wyoming-bridge-backup
  cp -a /etc/systemd/system/wyoming-bridge.service ./wyoming-bridge.service.before-go
  install -m 0644 /opt/light-tts/wyoming-bridge-purego/deploy/wyoming-bridge-go.service \
    /etc/systemd/system/wyoming-bridge.service
  systemctl daemon-reload
  systemctl restart wyoming-bridge.service
  systemctl status wyoming-bridge.service --no-pager
'
```
注意：`wyoming-bridge-go.service` 安装成 `wyoming-bridge.service` 后，unit 名以文件名为准，端口
仍是 10300/7860，Home Assistant 无需改配置。`After=melo-tts-api.service funasr-openai.service`
在 go unit 中**没有**写依赖（纯 Go 不依赖 Python）；Python 服务保留运行以便回滚，确认稳定后
再决定是否 `systemctl stop melo-tts-api.service funasr-openai.service` 以释放内存（停止后回滚
需先启动它们）。

### Step 5：回滚（任一异常立即执行）

```bash
ssh root@192.168.0.111 '
  systemctl stop wyoming-bridge.service
  install -m 0644 /root/wyoming-bridge-backup/wyoming-bridge.service.before-go \
    /etc/systemd/system/wyoming-bridge.service
  systemctl daemon-reload
  systemctl start wyoming-bridge.service
  systemctl is-active melo-tts-api.service funasr-openai.service wyoming-bridge.service
  systemctl status wyoming-bridge.service --no-pager
'
# 确认 /api/settings、TTS（HTTP）、ASR（HTTP）恢复；再 disable 预览 unit
```
- 回滚后旧二进制 `/opt/light-tts/wyoming-bridge/wyoming-bridge` 未动；新目录保留供排查。
- settings 格式未变（仍是 `{"speed":...,"silence_scale":...}`），无需回滚 settings；若预览时
  改过生产 settings，恢复 Step 0 的备份。

## 7. 风险与验收门槛（切生产前不切）

1. **内存（最关键）**：N150 8GB，约 6.7GB available。纯 Go 双后端本机短句峰值约 1.9–2.3GB。
   **已接入 `stt/vad` 分段**（默认 ≤10s、Silero VAD + 能量回退；`-vad-max-seconds` 可改，建议 8–10s）：
   本机 int8 实测 13.6s 分段峰值 2.68GB、42s 分段峰值 2.98GB（整段 int8 为 9.78GB）；42s 分段
   文本与整段逐字一致。长音频仍应使用 int8 + VAD + `GOMEMLIMIT`/systemd `MemoryHigh/MemoryMax`，
   不要与其它模型并发；fp32 长音频分段未实测（默认 10s 单段推算 4–5GB，8GB 机器不建议）。
   - N150 新预览（新 SIMD `2c1af85b…`）：2s/13.6s/42s（int8 + VAD，42s 串行 **21.103s**、峰值
     **3.409GB**，无 OOM；TTS v00 后 1.992GB、流式后 2.387GB、13.6s 后 3.120GB；双后端已加载）。
   - **上一版二进制**（SIMD `8d7e…`、default `0c5a…`，非本轮新二进制）并发实测：2 TTS + 2 ASR 峰值
     2.40GB/最低 avail 5.38GB；42s ASR + 短 TTS 峰值 3.04GB/最低 avail 4.74GB；无 OOM/重启。
     短句/单 42s 并发下 8GB 有余量；**本轮新二进制未重复并发/混合/默认测试**。
   - 切生产前仍需生产切换/回滚演练、多路 42s / 42s+v00 / 与其它 Python 重负载并发、新二进制默认/
     并发/混合复测、更高负载/更长音频；仍可只切 TTS（保留 ASR HTTP 回滚）；长音频安全边界与 VAD
     质量需用生产语料回归。
2. **TTS 性能**：本机最新（2026-12-24 第六阶段 / TTS 第五阶段 tap 融合 conv1d）`"。"` 默认
   1.01–1.15s / SIMD **200ms min / 217ms 中位**；v00 `你好世界。` 默认 3.82–4.00s / SIMD
   **541ms min / 560ms 中位**（本机 SIMD RTF≈0.53）。**N150 新预览（新 SIMD 二进制 `2c1af85b…`）**：
   `"。"` **0.522s**、v00 **1.915s**（1.022s 音频，RTF≈1.87，仍约 **1.9x 实时**）、流式输入
   **2.314s**；**TTS 仍是切生产的主要门槛**；先异步/低并发/短句，下一步继续优化
   1×1 conv 接入 tap、2×32/预取/K 展开、ConvTranspose/Pad。**ASR 在 N150 已达到实时（RTF≈0.50）**，
   不再单独作为切生产阻塞项，但 ASR 文本与 FunASR 的差异需语料回归（见第 4 项）。**上一版二进制**
   默认构建也已验证：TTS 短句 2.056s / v00 8.556s、ASR 2s 1.584s（无 SIMD 正确但 TTS 更慢）；
   新默认二进制 `4d9e754c…` 未单独实测；并发/混合见 §5.1 上一版补充；仍缺生产切换/回滚演练与
   更高并发/多路长音频。
3. **磁盘**：3.5G 可用；只上传 int8 ASR（240MB）+ 二进制（~20MB）；不要把 fp32 895MB、Go
   工具链（若可避免）、整个 `GOMODCACHE`/源码留在 N150。
4. **ASR 质量/文本差异**：int8 可能退化；`stt/sensevoice` 与 FunASR 解码/后处理不同。**已实测
   同一个 2s 音频：FunASR HTTP 返回 `开放时间`，纯 Go int8 返回 `开饭时间`**；混合/回滚 ASR 时
   文本会变。切前必须用生产语料对比 CER/WER、关键词、标点/数字行为（当前 ITN=false、
   Language=auto 与现网对齐）。
5. **格式**：go ASR 仅 16k mono 16-bit；UI 非 WAV/非 16k 仍依赖 ffmpeg（N150 需保留 ffmpeg）；
   Wyoming 上游若发 44.1k/立体声会报错。
6. **两后端同时加载/并发**：短句本机约 1.9–2.3GB；N150 新预览整进程峰值：TTS v00 后约 1.992GB、
   流式后约 2.387GB、13.6s 后约 3.120GB、42s 串行后约 3.409GB；上一版二进制并发 2 TTS+2 ASR 为
   2.40GB、42s+短 TTS 为 3.04GB（最低 avail 4.74GB），均无 OOM（上一版，非新二进制）。N150 还要留
   系统/回滚 Python 服务余量。`GOMEMLIMIT` 是软限制不是硬上限；务必配合 cgroup `MemoryHigh/MemoryMax`
   与监控。
7. **不在 N150 上并发跑其它模型测试/长音频**；先单后端、后双后端、串行验证。
8. **验收建议（最低）**：N150 已完成新二进制非生产预览（2s/13.6s/42s ASR 全匹配、TTS、完整 Wyoming）；
   **上一版二进制**已测默认构建、2TTS+2ASR 并发、42s+短 TTS 并发、两个混合后端；切生产前仍需：
   生产切换/回滚演练、新默认二进制/新二进制并发与混合复测、多路 42s/更高并发、完整单二进制
   非 WAV 上传、TTS 性能达标评估、ASR 生产语料回归（FunASR vs 纯 Go int8 文本差异）；记录 N150
   实测 RTF/耗时后再决定是否切生产。

## 8. N150 执行前检查清单（勾选）

- [ ] 已备份 `wyoming-bridge.service`、`settings.json`、旧 binary sha；确认 Python 服务 active
- [x] 已构建默认 + SIMD 二进制；`file`/`sha256sum` 已记录；**上一版** SIMD/default 已在 N150 预览验证（无 SIGILL；默认短句/v00/2s 正确，TTS 慢约 3–4×）；本轮新 SIMD `2c1af85b…` 完成完整 Wyoming；新默认 `4d9e754c…` 未单独实测
- [x] 已上传默认 + SIMD 二进制到 `/opt/light-tts/wyoming-bridge-purego/`（新增目录），未覆盖旧目录
- [x] `/opt/light-tts/models/vits-melo-tts-zh_en` 七个文件 `sha256sum -c` 通过
- [x] `/opt/asr-go/models/sensevoice/{model.int8.onnx,tokens.txt,vad/silero_vad.onnx}` 校验通过；测试 WAV 已上传
- [x] N150 磁盘仍 ≥3G；没有上传 fp32 模型/Go 工具链/整份模块缓存
- [x] N150 预览端口 11300/17860 + 单独 settings 验证 `/api/tts` `"。"`、`/api/tts/stream`、
      `/api/asr` 2s WAV 成功（上一版）；本轮新 SIMD 重跑完整 Wyoming 协议（TTS `。` 0.522s / v00 1.915s / 流式 2.314s、
      ASR 2s 1.068s / 13.6s 6.757s / 42s 21.103s）通过；42s 峰值约 3.409GB、journal 无 OOM/重启；
      2s/13.6s/42s 文本全匹配，FAILURES 0
- [x] 验证期间生产 10300/7860 与 Python 服务仍正常；未改生产 settings
- [x] 明确 go ASR 长音频边界：默认 VAD ≤10s、int8；N150 新预览 2s/13.6s/42s 分段均已验证（42s 串行 21.103s/峰值 3.409GB；上一版并发 42s+TTS 27.7s/3.04GB）；`-vad=false` 不得用于长音频
- [x] （上一版二进制 `8d7e…`/`0c5a…`，非新二进制）并发安全：2 TTS+2 ASR 同时（墙钟 5.66s，峰值 2.40GB）、42s ASR+短 TTS 同时（墙钟 27.7s，峰值 3.04GB）；最低 available 4.74GB，无 OOM/重启；新二进制未重复并发测试
- [x] （上一版二进制）混合后端：go TTS+http ASR、http TTS+go ASR 均可用（峰值 0.87–1.09GB）；2s 文本 FunASR=`开放时间` vs go=`开饭时间`，ASR 切换需生产语料回归；非协议 bug
- [x] N150 新预览 SIMD v00 1.915s（RTF≈1.87）；上一版默认构建短句 2.056s / v00 8.556s；上一版并发下 TTS v00 stream 5.28s；ASR 新预览已实时（RTF≈0.50）；结论：**TTS 仍是切生产主要门槛，暂不切生产**
- [ ] 已做一次生产切换与回滚演练（新预览与上一版并发/默认/混合已完成；仍未切生产、未做生产回滚演练）
- [ ] 未切生产：go unit 尚未安装为 `wyoming-bridge.service`；当前生产仍为 HTTP 后端

## 9. 文件

- `wyoming-bridge-http.service`：现网 HTTP 基线（旧 binary + FunASR/MeloTTS；用于备份/回滚参考）
- `wyoming-bridge-go.service`：纯 Go 双后端候选（生产端口 10300/7860；验收后才安装为
  `wyoming-bridge.service`）
- `wyoming-bridge-go-preview.service`：备用端口 11300/17860 预览（loopback，独立 settings，低内存上限）
- `asr-models.sha256`、`tts-models.sha256`：模型文件校验清单
- 本 README
