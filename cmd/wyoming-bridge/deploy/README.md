# N150 部署清单（生产端口已切纯 Go 试运行；Python 保留回滚）

本目录是 `cmd/wyoming-bridge` 的 **N150 落地准备材料**：systemd 示例、Go 构建/并排安装说明、
模型目录规划、并行验证/切换/回滚步骤。

> **2026-12-24 状态**：已执行**非生产预览**（备用端口 11300/17860 + 独立 settings），
> 上传二进制/int8 模型/VAD 到新目录，实测后已停止预览进程；**未改生产 `/root/n150/wyoming-bridge`、
> 生产 unit/端口/settings，未切生产**。预览结果见 §5.1。生产切换前仍需评估性能/验收。

> **最新（2026-12-24 第十四阶段）**：新 SIMD `30f8f82c…a00353`、default `b31ce4b6…ff54d` 完成非生产预览（11300/17860、独立 settings、`GOMEMLIMIT=3GiB GOMAXPROCS=4`；已停止）：TTS `。` **0.317s**、v00 **1.257s（RTF≈1.23，仍约 1.2x 实时）**、流式 **1.379s**；ASR 2s **0.825s**、13.6s **5.550s**、42s **18.266s**（RTF≈0.41–0.44），文本全匹配、FAILURES 0、峰值 RSS 3.361GB；生产 10300/7860、三服务、settings 未变；未切生产；TTS no-go、ASR 当前 no-go 维持。上一版 `4eee82f6…`（第十三阶段前）TTS 0.424/1.317/1.446s、ASR 0.903/5.823/19.298s。本轮修复默认未启用 Profiler 的逐节点 `ReadMemStats` 开销（见 CHANGELOG/MODEL）；本机 `tts-e2e` 419.0ms、短句 120.9–128.8ms；与优化前 bit-identical。此前“B 已到上限”为当时结论，已修正；仍不做 INT8/量化/汇编（用户选 B）。

> **最新（2026-12-24 第十五阶段）**：生产端口 10300/7860 已按用户要求切到纯 Go（SIMD `8a92b7f9…7276e2`、default `cf64cc74…3c736`），Python 两服务保留运行作回滚；unit 已加 `GOMEMLIMIT=3GiB`、`GOMAXPROCS=4`；备份 `/root/n150-backup-go-cutover/`。15:01 曾因峰值 6.4GB 被 OOM 杀（systemd 自动重启，见 CHANGELOG）；之后落地内存规划（最后使用释放槽位）与 conv 列块并行：N150 三句单跑 maxrss 3012→1465MB、生产完整测试峰值 RSS 5.88→2.533GB；生产复测 TTS 0.316/1.279/1.389s（v00 RTF≈1.25，不写已实时）、ASR 0.781/4.939/14.475s、文本全匹配 FAILURES 0、页面 7860/10300 正常。正式 TTS no-go、ASR no-go 结论维持；当前为试运行，未回滚 Python。覆盖运行中二进制须上传 `.new` 后 `mv`，直接覆盖会 ETXTBSY。

> **最新（2026-12-25 第十六阶段）**：运行期 float32 缓冲区池已部署；新 SIMD `e1a28aba…071a`、default `926ea60b…41ed`。生产复测 TTS 0.305/1.250/1.382s、ASR 0.851/4.978/14.343s、FAILURES 0、峰值 RSS 2.590GB（略高于 2.533GB，仍安全）；`GOMEMLIMIT=3GiB`/`GOMAXPROCS=4` 保留；Python 保留回滚。VAD 小形状 Conv 输出必须零初始化（池化回归修复），Slice 暂不池化；备份 `wyoming-bridge-simd-8a92b7f9`、`wyoming-bridge.service.before-stage16`。

> **最新（2026-12-25 第十七阶段）**：5x16 热块 AVX2+FMA Go 汇编已部署（仅 SIMD 构建）；新 SIMD `fa18ca79…67bd`、default `69bd47bd…d248`。生产复测 TTS 0.224/0.761/0.864s（v00 RTF≈0.745，首次快于实时）、ASR 0.836/4.968/14.417s、FAILURES 0、峰值 RSS 2.580GB；备份 `wyoming-bridge-simd-e1a28aba`、`wyoming-bridge.service.before-stage17`；GOMEMLIMIT=3GiB/GOMAXPROCS=4 保留；Python 保留回滚。仅 5x16 试验，其它算子/ASR 未汇编；默认构建纯 Go。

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
- 参考（第八阶段最新值）：本机单 TTS `"。"` SIMD **完整 176.6ms（多次 173–174ms）**、默认 1.039–1.124s；v00 SIMD **完整 515ms（多次 489–524ms）**、默认 3.80–3.99s；`a。` SIMD **184.4ms**、默认 1.171–1.357s；ASR int8 SIMD 2s **0.319/0.336s**、13.6s 整段 **1.679s**、13.6s 分段 **1.825s/2.687GB**（默认 2s 0.604/0.636s、13.6s 3.616s；见 `tts/melotts/README.md` 与 `stt/sensevoice/PERF.md`）。上表联合烟测采集于 VAD/ConvTranspose 与后续优化之前的阶段，耗时偏保守。

### 5.1 N150 非生产预览实测（第十二阶段，最新二进制；已完成，未切生产）

环境：N150 `speech-test`（4 核 Intel N150，AVX2/FMA），最新 SIMD 二进制
`/opt/light-tts/wyoming-bridge-purego/wyoming-bridge-simd`（SHA256 `4eee82f6…5defed`；
同轮默认二进制 `f024f404…12152f`，本轮未单独 N150 实测），双 go 后端、int8 ASR、Silero VAD、
`GOMEMLIMIT=3GiB GOMAXPROCS=4`；监听 `127.0.0.1:11300` / `127.0.0.1:17860`，
独立预览 settings。现网 `10300/7860`、`funasr-openai.service`、`melo-tts-api.service`、
`wyoming-bridge.service` 与生产 settings 全程未动；预览已停止、`11300/17860` 已释放；**未切生产**。**第十三阶段（B 扩展失败实验已全部回滚）无新代码/新二进制、无新 N150 预览；最新 N150 仍为下方 `4eee82f6…` 第十二阶段预览结果。**
测试为串行、无其它重负载；用 raw-socket Python 按 Wyoming 协议逐事件验证。
**最新二进制**（`4eee82f6…`）完成完整 Wyoming；**上一版 `f6fe39b4…`** 完成第十一阶段完整 Wyoming
（见下节历史）；TTS 构建变体 A/B/C/D/E 见下节（干净 `3d98c26` 副本，变体测试时当前默认 `1ef1d24b…`）；
**更早 `511a91c9…` / `83af9c95…`** 完成第八阶段 ASR 五语种回归/混合/回滚准备（见后节，已标注为非最新）；
`1b49cb35…` / `2c1af85b…` / `8d7ec91d…` 见后节历史。

#### 完整 Wyoming 协议验证（第十二阶段，最新二进制；保留逐事件结果）

| 事件/用例 | 收到的 Wyoming 事件 | 音频/文本结果 | 耗时 |
|---|---|---|---:|
| `describe` | `info`（version 1.12.0；tts=`MeloTTS`，asr=`FunASR`） | — | — |
| `ping` (`text=n150-preview`) | `pong`（text 原样） | — | — |
| TTS `synthesize` `"。"` | `audio-start` → **2× `audio-chunk`** → `audio-stop`（4 事件） | 4504B PCM / 2252 样本 / 0.051s；rate=44100,width=2,channels=1 | 总 **0.424s** |
| TTS `synthesize` `你好世界。`（v00） | `audio-start` → **22× `audio-chunk`** → `audio-stop`（24 事件） | 90112B PCM / 45056 样本 / 1.022s；44100/2/1 | 总 **1.317s**（**RTF≈1.29**；上一版 1.432s，约 −8%） |
| TTS 流式输入：`synthesize-start` → 2× `synthesize-chunk`（“你好”“世界。”）→ `synthesize`（空文本）→ `synthesize-stop` | `audio-start` → **22× `audio-chunk`** → `audio-stop` → `synthesize-stopped`（25 事件） | 90112B / 45056 样本 / 1.022s；44100/2/1 | 总 **1.446s**（22 chunks/90112B，`synthesize-stopped` 正常） |
| ASR 2s：`transcribe` → `audio-start` → **16× `audio-chunk`** → `audio-stop` | `transcript` = `开饭时间` | 32000 帧 / 2.00s / 64000B | **0.903s**（RTF **0.452**） |
| ASR 13.6s（VAD 分段） | `transcript` = 66 字标准文案（逐字一致） | 217600 帧 / 13.60s / 435200B / 107 chunks | **5.823s**（RTF **0.428**） |
| ASR 42s（VAD 分段；3×13.6s 样本） | `transcript` = 198 字（3× 标准文案，逐字一致） | 672000 帧 / 42.00s / 1,344,000B / 329 chunks | **19.298s**（RTF **0.459**） |
| 峰值 RSS | TTS v00 后 **1.971GB**、流式后 **2.405GB**、13.6s 后 **3.083GB**、42s 后 **3.366GB** | 无 OOM | — |
| 停止后 | 11300/17860 关闭；生产 HTTP 200 / 服务 active；生产 unit/服务与 settings 未动 | — | — |

- 42s 测试音频为 `/opt/asr-go/models/sensevoice/test_wavs/long_3x13s_42s.wav`；2s/13.6s 为 `zh_2s.wav`/`zh_13_6s.wav`。
- 2s/13.6s/42s 文本分别全匹配（42s 3× 标准文案逐字一致），**FAILURES 0**；事件序列、`audio-start`
  格式字段、多个 `audio-chunk` 的 raw PCM 字节数、`audio-stop`、流式输入的 `synthesize-stopped`、
  ASR `transcript` 均符合预期。直接 `synthesize` 不发送 `synthesize-stopped`、流式输入结束才发送，
  是原 bridge 协议设计（不是 bug）。
- 峰值 RSS：TTS v00 后 **1.971GB**、流式后 **2.405GB**、13.6s 后 **3.083GB**、42s 后 **3.366GB**；
  无 OOM；停止后生产 HTTP 200 / 服务 active；生产 settings SHA 未变。
- **本轮 ASR 2s/13.6s/42s = 0.903/5.823/19.298s（RTF 0.452/0.428/0.459），文本全匹配；仍约实时但慢于
  FunASR/sherpa。**
- **B 方案低风险优化（第十二阶段，已落地；用户选 B，不做 INT8/汇编）**：
  - 同类型 Cast/单输入 Concat 清理：`internal/optimize/noop_cast.go`（`eliminateNoopCast`）；pipeline 在
    `fold_constants` 后新增 `eliminate_noop_cast`；保守静态类型推断，仅删除源/目标类型相同且非图输出的
    Cast、单输入 Concat；异类型/类型未知/图输出保留；测试 `internal/optimize/noop_cast_test.go`。TTS 静态
    扫描约 **303 个同类型 Cast、1 个单输入 Concat**，**实际删除数量未单独统计**。
  - Pad 并行：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel(len(out), workers, ...)`
    按输出区间并行，`padParallelMin=2048`，`activeActConfig.ParallelOpsWorkers()` 优先否则 `GOMAXPROCS`，
    `UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；测试
    `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）；TTS 154 个
    Pad v00 串行 **18.22ms** → 并行 **9.68ms**；ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。
  - 非 same-shape `binaryOp.func4` **未改**（v00 124 次/2.59ms，约 0.6%；短句 248 次/1.79ms；降阈值收益
    <0.5%，停止）；共享 bias 广播已在 `289a271`（每行 low/high 合并，5x16 每 tile 10→5 次），本轮无新内核
    改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 更慢已停。
  - 本机最后（含折叠 + noop + Pad）：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding
    438.6ms；harness 366–413ms）、短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建
    v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句
    **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go
    **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**。**B 方案已到上限（第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览；当前 v00 本机 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）。**
- **结论：ASR 仍约实时（RTF≈0.43–0.46）但慢于 FunASR/sherpa；TTS v00 约 1.317s /
  1.022s 音频（RTF≈1.29），仍约 1.3x 实时，不要写已实时；TTS 仍是切生产的主要门槛。
  ASR 当前建议 no-go 切生产、TTS no-go 维持；用户选 B（安全小优化、不做 INT8/汇编）。生产仍为
  HTTP 后端，未切生产。**
- **未验证**：最新二进制（`4eee82f6…`）并发/默认/混合/语料/变体复测（上一版 `f6fe39b4…` 完成第十一阶段
  预览、`02f2df2c…` 完成第十阶段预览、`1ef1d24b…` 完成第九阶段完整 Wyoming、更早 `511a91c9…` 已完成
  五语种回归/混合/回滚准备、`1b49cb35…` 已测并发，见后节）、最新默认二进制 `f024f404…` N150 实测、
  生产切换/回滚演练、完整单二进制非 WAV 上传、fp32 长音频分段。
- 清理/生产确认：预览已停止、`11300/17860` 已释放；生产 `10300/7860`、三服务与生产 settings
  全程未动（未切生产）；预览产物保留供复测。

#### 与现网 Python / sherpa C++ 对比（同模型，已核实）

- **TTS**：N150 Python `melo-tts-api/app.py` 的 `MODEL_DIR=/opt/light-tts/models/vits-melo-tts-zh_en`，
  加载同一 `model.onnx`（sha256 `bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d`，
  与 Go 本地 `tts-model` 相同）；Python 用 **sherpa-onnx C++/ORT**（`MELO_THREADS=4`），Go 用纯 Go ONNX
  运行时 + Go FST/lexicon 前端。**不是不同模型**，性能差来自运行时/前端实现。N150 Python 实测（只读请求）：
  TTS `。` **0.179s**、v00 **0.696s**（RTF≈**0.68**，实时）；Go 最新 **0.424s / 1.317s（RTF≈1.29）**，
  仍慢于 Python。
- **ASR**：Go int8 ONNX、Python FunASR（PyTorch）与 `sherpa-onnx` C++/ORT（2.0.4，N150
  `/opt/tts/bin/python`）使用同一模型家族/同一 `model.int8.onnx` + tokens，但管线/精度不同。
  **已核实**：sherpa-onnx 2.0.4 4 线程加载同一 `model.int8.onnx`：`zh_2s.wav` → **`开饭时间`**
  （**0.144–0.154s**）、13.6s → 标准 66 rune（**0.889–0.970s**），与 Go 一致；本机 Go fp32 对 2s 也
  `开饭时间`。因此 **`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，
  不是 Go 前端/int8 bug**。Python FunASR：2s 首次 **2.834s**（含懒加载；`开放时间`）、13.6s
  **1.429s**、42s **4.729s**（RTF≈0.11）；Go 最新：2s **0.903s**（`开饭时间`）、13.6s **5.823s**、
  42s **19.298s**（RTF≈0.459）。sherpa C++ 同模型仍明显快于 Go（此前约 **6–6.6×**；2s 0.144–0.154s
  vs Go 0.903s/此前 0.934–0.979s；13.6s 0.889–0.970s vs Go 5.823s/此前 6.104–6.308s；倍率随轮次/热态
  波动）。N150 支持 AVX-VNNI，但 Go 1.26 `archsimd` 无可用的 uint8×int8 VNNI 封装；纯 Go 约束下内核
  已接近上限，**不再重构 matmul 内核**；详见 [QA.md](../../../stt/sensevoice/QA.md)。
- **结论：当前 Python 生产版 TTS/ASR 与 sherpa C++ 均比纯 Go 快；纯 Go 功能已完整，但 TTS 仍约
  1.3x 实时（未实时）、ASR 慢于 FunASR 且慢于 sherpa C++。TTS no-go（保留现网
  Python，等 RTF≈1.0 以内再评估）；**五语种回归（更早 `511a91c9…`）后，ASR 当前建议 no-go 切生产**
  （en int8 `gold→code`、ja/ko/zh_2s 差异）；若未来强需求去 Python/PyTorch，仅以混合 `http TTS + go ASR`
  非关键小流量灰度并保留 FunASR 回滚；不整体切双 go。文本基线需明确并做生产语料回归。用户选 B
  （安全小优化、不做 INT8/汇编）；B 方案已到上限（安全小优化预期 <1–2%；B 扩展失败已回滚；无新代码/新二进制）。**


#### TTS 构建变体 A/B/C/D/E（TTS 第九阶段收尾；干净 3d98c26 副本；变体测试时当前默认 1ef1d24b…，非最新 4eee82f6…；2026-12-24 20:24–20:27）

- 源：`git archive 3d98c26` 解到 `/tmp/tts-variants/src`，各变体独立副本；**未改共享工作树**。
  构建：Go 1.26.8，`GOEXPERIMENT=simd CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath`；
  D 额外 `GOAMD64=v3`。只测 TTS：`-tts-backend=go -asr-backend=http`（ASR 不调用），
  `GOMEMLIMIT=3GiB GOMAXPROCS=4`、`11300/17860`、独立 settings；每轮独立启停；无 ASR/长音频。
- 配置：A `conv1dTapNarrowTailsEnabled=true`；B `conv1dTap5RowsEnabled=false`；C
  `conv1dParallelMinWork=200_000`；D 源码不变 + `GOAMD64=v3`；E=A+C。其余默认。
- 注：变体测试时 N150 现有 `wyoming-bridge-simd`（SHA `1ef1d24b…4277f5`）的 `go version -m` 为
  `vcs.revision=19c7661a…+dirty`，**并非干净 `3d98c26`**；因此同时测了“当前默认”和干净 base，
  变体间以干净 base 为同构建参照，不把构建差异归因到变量。
- 测试：每轮 warm-up 1 次后，`。`/v00/`a。` 各 3 次；`。`=2252 帧、v00=45056 帧断言；当前/base/A/C/E
  各测 2 轮（合并 6 次），B/D 1 轮（3 次）。`a。` 长度随机（见风险），不作主判据。

| 变体（SHA256 短） | 配置 | `。` 中位/min（6 次） | v00 中位/min（6 次） | VmHWM |
|---|---|---|---:|---:|
| 变体测试时当前默认 `1ef1d24b…` | `19c7661a` dirty 构建 | **0.4880 / 0.4668** | **1.5269 / 1.4924** | 1763MB |
| 干净 base `55eed73f…` | `3d98c26` 无改动 | 0.4991 / 0.4684 | 1.5316 / 1.4977 | 1832MB |
| A `2996f693…` | NarrowTails=true | 0.4849 / 0.4666 | 1.5432 / 1.5038 | 2110MB |
| B `4afbb42b…` | 5Rows=false（3 次） | 0.4963 / 0.4701 | 1.6287 / 1.5543 | 1760MB |
| C `c327443e…` | ParallelMinWork=200k | 0.4883 / 0.4680 | 1.5351 / 1.5018 | 1763MB |
| D `c21a7e75…` | GOAMD64=v3（3 次） | 0.4908 / 0.4638 | 1.5660 / 1.4996 | 2113MB |
| E `818cd222…` | A+C | 0.4918 / 0.4654 | 1.5517 / 1.5112 | 1740MB |

- 相对干净 base：A/C/E 短句中位分别 -2.8%/-2.2%/-1.5%，但 v00 分别 **+0.8%/+0.2%/+1.3%**；B v00
  **+6.3%**；D v00 **+2.2%**。相对变体测试时当前默认：A/C/E 的 v00 均慢 0.5–1.6%，短句差异 -0.6%~+0.8%，
  **没有任何变体在两个固定输出上同时优于当前默认**；当前默认 v00 中位/最短仍最好/并列最好。
- 全部 200、`。`/v00 帧数正确；TTS-only 进程 VmHWM 1.69–2.11GB、最低 available 4669–5074MB，无
  danger/OOM/重启。`a。` 正常生成但输出帧数随机（2662/4606/13312 帧），耗时受音频长度影响，不作主判据。
- **结论：不改默认**。保持 `conv1dTapNarrowTailsEnabled=false`、`conv1dTap5RowsEnabled=true`、
  `conv1dParallelMinWork=500_000`、`GOAMD64=v1`；A/C/E 仅有噪声级短句优势、v00 反而略慢；B/D
  无收益或回退。结果记录于 `/root/n150/work/n150-tts-variants-phase9.md`；A/C/E 可作后续 profile
  候选，不应现在改默认/改代码。**最新 `4eee82f6…` 未重复变体测试（上一版 `f6fe39b4…`、`02f2df2c…` 亦未重复）；最新默认 `f024f404…` 未 N150 实测。**本轮未改源码、未改 unit/生产 settings、未 commit。
- 清理/生产：所有预览已停、`11300/17860` 关闭；N150 `/tmp/tts-variants-phase9/` 已删除；生产 PID
  98/90/91 未变、三服务 active、`/` 200、`/api/settings` 200、settings SHA 未变；无 OOM；未切生产。

#### 上一版二进制（f6fe39b4… / 0c3a097c…）第十一阶段预览历史（非最新 4eee82f6…；已清理）

**以下为上一版二进制**（SIMD `f6fe39b4…9c1b75`、default `0c3a097c…c401a2`；默认未单独 N150 实测），
**不是最新 `4eee82f6…5defed` / `f024f404…12152f`**；最新二进制未重复该轮后的语料/混合/并发/变体测试。
该轮完整 Wyoming 串行预览（阶段十一）为：TTS `。` **0.435s**、v00 **1.432s**（RTF≈1.40）、流式 **1.421s**；
ASR 2s **0.931s**（RTF 0.466）、13.6s **6.131s**（0.451）、42s **20.273s**（0.483），文本全匹配、FAILURES 0；
峰值 RSS 1.983/2.390/3.120/3.406GB；无 OOM；预览停止、11300/17860 关闭；生产未动。

#### 更早二进制（02f2df2c… / 98a5e5c4…）第十阶段预览历史（非最新 4eee82f6…；已清理）

**以下为上一版二进制**（SIMD `02f2df2c…d260ce`、default `98a5e5c4…3d69ac`；默认未单独 N150 实测），
**不是最新 `4eee82f6…5defed` / `f024f404…12152f`**，也不是上一版 `f6fe39b4…` / `0c3a097c…`；最新二进制未重复该轮后的语料/混合/并发/变体测试。
该轮完整 Wyoming 串行预览（阶段十）为：TTS `。` **0.455s**、v00 **1.411s**（RTF≈1.38）、流式 **1.477s**；
ASR 2s **0.944s**（RTF 0.472）、13.6s **7.027s**（0.517）、42s **21.083s**（0.502），文本全匹配、FAILURES 0；
峰值 RSS 1.998/2.380/3.118/3.404GB；无 OOM；预览停止、11300/17860 关闭；生产未动。

#### 更早二进制（1ef1d24b… / fd1c5e71…）第九阶段预览历史（非最新 4eee82f6…；已清理）

**以下为上一版二进制**（SIMD `1ef1d24b…4277f5`、default `fd1c5e71…d4ba6`；默认未单独 N150 实测），
**不是最新 `4eee82f6…5defed` / `f024f404…12152f`**，也不是 `f6fe39b4…` / `0c3a097c…`、`02f2df2c…` / `98a5e5c4…`；最新二进制未重复该轮后的语料/混合/并发/变体测试。
该轮完整 Wyoming 串行预览（阶段九）为：TTS `。` **0.461s**、v00 **1.444s**（RTF≈1.41）、流式 **1.505s**；
ASR 2s **0.934s**（RTF 0.467）、13.6s **6.104s**（0.449）、42s **20.380s**（0.485），文本全匹配、FAILURES 0；
峰值 RSS 1.996/2.389/3.121/3.404GB；无 OOM；预览停止、11300/17860 关闭；生产未动。

#### 更早二进制（511a91c9… / 83af9c95…）ASR 五语种回归 + 混合后端 + 回滚准备（非最新 4eee82f6…；2026-12-24 20:05–20:08）

**以下测试使用更早二进制**（SIMD `511a91c9…c239b`、default `83af9c95…158d`），**不是最新
`4eee82f6…5defed` / `f024f404…12152f`，也不是上一版 `f6fe39b4…9c1b75` / `0c3a097c…c401a2`、`02f2df2c…d260ce` /
`98a5e5c4…3d69ac` 或更早 `1ef1d24b…4277f5` / `fd1c5e71…d4ba6`**；最新二进制未重复语料/混合/并发测试，最新默认 `f024f404…` 未 N150 实测。该更早版本的完整 Wyoming 串行预览（阶段八）为：TTS `。` 0.472s、
v00 1.540s、流式 1.622s；ASR 2s 0.932s（RTF 0.466）、13.6s 6.308s（0.464）、42s 20.454s（0.487）；
峰值 RSS 1.987/2.401/3.118/3.402GB；FAILURES 0（保留为阶段八历史）。
环境：该更早版本 SIMD `511a91c9…c239b`；语料上传/复制到 N150 `/tmp/asr-regression/`（7 个 16k mono
16-bit WAV：`zh/en/ja/ko/yue.wav`、`zh_2s.wav`、`zh_13_6s.wav`，未覆盖模型目录）。A=现网 FunASR
`http://127.0.0.1:8001/v1/audio/transcriptions`（`model=sensevoice`，服务默认 auto/use_itn=false）；
B=纯 Go 预览 `-tts-backend=http -asr-backend=go -asr-model=int8`，端点
`http://127.0.0.1:17860/api/asr`（auto、itn=false）。**只做逐样本文本相等/差异对比，不是 CER/WER 评测**。
完整记录见 `/root/n150/work/n150-asr-regression.md`。

| 文件 | 时长 | FunASR 文本/耗时 | 纯 Go int8 文本/耗时 | 相同？ |
|---|---:|---|---|---|
| `zh.wav` | 5.59s | `开饭时间早上九点至下午五点` / 0.566s | 同左 / 2.296s | **是** |
| `en.wav` | 7.15s | `...fifty pieces of gold` / 0.658s | `...fifty pieces of code` / 2.869s | **否**（int8 `gold→code`） |
| `ja.wav` | 7.20s | `...持っていけない...` / 0.740s | `...持っていきない...` / 3.112s | **否**（此前 fp32/Go 同样差异） |
| `ko.wav` | 4.61s | `조 금만 생각 을 하 면서 살 면 훨씬 편할 거야` / 0.475s | `조금만 생각을 하면서 살면 훨씬 편할 거야` / 1.874s | **否**（FunASR 词内空格异常） |
| `yue.wav` | 5.15s | `呢几个字都表达唔到我想讲嘅意思` / 0.498s | 同左 / 2.071s | **是** |
| `zh_2s.wav` | 2.00s | `开放时间` / 0.262s | `开饭时间` / 1.026s | **否**（FunASR PyTorch 管线差异；Go 与 sherpa C++ 一致） |
| `zh_13_6s.wav` | 13.60s | 66 字标准文案 / 1.517s | 同左 / 5.662s | **是** |

- **3/7 完全相同，4/7 有差异**；`zh.wav` 两者均 `开饭时间早上九点至下午五点`；`en.wav` 的
  `gold→code` 是 int8 质量退化（Go 前端/协议无 bug）；`ja` 差异此前 fp32/Go 也存在；`ko` 空格差异；
  `zh_2s` 已确认 Go 与 sherpa C++ 同 int8 一致。样本仅 7 条，不能推断整体质量或做 CER/WER 结论。
- 首次/懒加载：FunASR 首次 `zh_2s` 0.312s（warm 0.262s）、Go 首次 1.058s（warm 1.026s）；本次
  FunASR 服务已在运行，**不是真正冷启动**（lead 此前冷启动 2.834s 属懒加载）；Go ASR 在 preview
  启动时加载，首次与 warm 接近。稳态 Go 比 FunASR 慢 **3.7–4.4×**（0.26–1.52s vs 1.03–5.66s）。
- 混合烟测：`http TTS + go ASR`：TTS 短句 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）；
  含 13.6s Go ASR 的进程 VmHWM **2975.1MB**、最低 available **3890.5MB**，无 OOM。
  `go TTS + http ASR`：TTS 短句 0.558s / v00 1.624s、ASR 2s 0.492s（`开放时间`）；VmHWM
  **1152.9MB**、最低 available **5712.2MB**，无 OOM。两个方向均可用。
- 回滚准备：已只读复制当前生产 unit/settings/旧 binary 到 `/root/n150-backup-phase8/`，
  `SHA256SUMS` 六项 `sha256sum -c` 全 OK；生产 unit SHA `04106789…b92be9`、旧 binary SHA
  `717ba08b…e7c83`、settings SHA `6a4674c3…fcca1684`；完整“备份→daemon-reload→restart→验证”
  命令清单见 `n150-asr-regression.md` §4.2；**未执行任何 systemctl 改生产**。
- **go/no-go（基于本轮回归收紧）**：TTS no-go；**ASR 当前建议 no-go 切生产**（`en gold→code`
  的 int8 退化、`ja/ko/zh_2s` 差异、稳态比 FunASR 慢 3.7–4.4× 且比 sherpa C++ 慢约 6–6.6×）。
  若业务强需求去 Python/PyTorch，须先定文本基线/int8 或 fp32 策略、扩大语料回归，并仅以
  `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚；不整体切双 go。用户尚未授权切生产。
- 清理/生产：预览 PID 4519（http TTS+go ASR）、4572（go TTS+http ASR）已 kill；`11300/17860`
  关闭；生产 PID 98/90/91 未变、三服务 active；`/` 200、`/api/settings` 200、settings SHA 未变；
  无 OOM；未改 unit、未切生产、未 commit；`/tmp/asr-regression` 保留。

#### 更早二进制（1b49cb35… / 23c6f05e…）并发 / 默认 / 混合验证（历史；非最新 4eee82f6…；已清理）

**以下测试使用更早二进制**（SIMD `1b49cb35…2fac51`、default `23c6f05e…5607`），
**不是更早 `511a91c9…c239b` / `83af9c95…158d`、`1ef1d24b…4277f5` / `fd1c5e71…d4ba6`、`02f2df2c…d260ce` / `98a5e5c4…3d69ac`、上一版 `f6fe39b4…9c1b75` / `0c3a097c…c401a2`，也不是最新 `4eee82f6…5defed` / `f024f404…12152f`**；
仅作历史参考。该版本的完整 Wyoming 串行预览（阶段七）为：TTS `。` 0.506s、
v00 1.753s、流式 1.855s；ASR 2s 0.979s（RTF 0.490）、13.6s 6.141s（0.452）、42s 20.563s（0.490）；
峰值 RSS 1.996/2.402/3.122/3.412GB；FAILURES 0（保留为阶段七历史）。同预览端口/settings、
`GOMEMLIMIT=3GiB GOMAXPROCS=4`、双 go/int8/VAD；0.2s 采样监控 VmHWM 与 `MemAvailable`
（<1GB 立即停止；实际最低 **3.52GB**，默认 42s 时，未触发）。完整记录见
`/root/n150/work/n150-concurrency-phase7.md`。

| 场景 | 请求/结果 | 峰值 / 最低 available |
|---|---|---|
| SIMD 并发 2 TTS + 2 ASR | 同时：TTS 短句 **1.007s**（2252 帧）；TTS v00 `/api/tts/stream` **3.868s**（90112B）；ASR 2s #1 **2.253s**、#2 **4.285s**（均 `开饭时间`）；墙钟 **4.286s** | VmHWM **2397.9MB**；最低 avail **4458.0MB** |
| SIMD 42s ASR + 短 TTS | 同时：ASR 42s **17.360s**，198 字 = 3× 标准文案逐字一致；TTS 短句 **0.802s**（2252 帧）；墙钟 **17.363s** | VmHWM **3031.6MB**；最低 avail **3821.2MB** |
| 默认构建（无 SIMD，顺序） | TTS 短句 **1.999s**（2252 帧）；ASR 2s **1.546s**（`开饭时间`）；TTS v00 **8.031s**（45056 帧 / 90156B）；ASR 42s **32.836s**（198 字匹配） | VmHWM **3395.1MB**；最低 avail **3522.1MB** |
| 混合 go TTS + http ASR | TTS 短句 0.592s（2252 帧）；ASR 2s 0.853s；FunASR 文本 **`开放时间`** | VmHWM **708.9MB**；最低 avail **6153.7MB** |
| 混合 http TTS + go ASR | TTS 短句 0.284s（2252 帧）；ASR 2s 1.918s（`开饭时间`） | VmHWM 停止时 **1092.6MB**；最低 avail **5835.1MB** |

- 所有请求 200，FAILURES 0，无 OOM/重启/danger；未发现 bridge 协议、锁或初始化 bug。该更早版本 SIMD
  在 2 TTS+2 ASR 与 42s+短 TTS 并发下稳定，新 tap/SIMD ASR 无异常。
- **ASR 文本差异归因已核实**：FunASR HTTP=`开放时间`；纯 Go int8 与 N150 sherpa-onnx C++
  （同一 `model.int8.onnx`，4 线程）均为 `开饭时间`（C++ 2s 0.144–0.154s / 13.6s 0.889–0.970s，见上
  “与现网 Python / sherpa C++ 对比”；Go 当时（阶段九）0.934–0.979s / 6.104–6.308s）。FunASR 差异是
  PyTorch 管线差异，不是 Go 前端/int8 bug；当时 C++ 比 Go 快约 6–6.6×；详见 [QA.md](../../../stt/sensevoice/QA.md)。
- 默认构建无 SIMD 正确（短句/v00/2s/42s 全匹配），但 TTS 明显慢于 SIMD（该更早版本：短句 1.999s vs
  0.506s；v00 8.031s vs 1.753s）；可作回退候选，不适合实时 TTS。
- 混合后端两个方向均可用且内存低（0.71–1.09GB vs 双 go 2.40–3.03GB）；但 ASR HTTP 与 Go 的 2s
  文本差异、TTS 性能仍限制直接切生产。
- 未测试：多路 42s、42s + v00、与其它 Python 重负载并发、生产切换/回滚演练。
- 清理/生产：每轮 kill 实际预览 PID（4004/4065/4116/4173），`11300/17860` 关闭；生产 PID
  98/90/91 未变，三服务 active；生产 `/` 200（53020B）、`/api/settings` 200；生产 settings
  SHA256 仍为 `6a4674c3…0fcca1684`；无 OOM；未创建/修改 unit，未切生产。
- **go/no-go（基于该更早版本；最新结论见 §7/上一版回归）**：不整体切双 go；TTS no-go（保留现网
  Python）；当时建议 ASR 有条件 go，**第八阶段五语种回归后已收紧为当前 no-go 切生产**（en int8
  `gold→code`、ja/ko/zh_2s 差异、Go 慢于 FunASR 3.7–4.4×/sherpa C++ 6–7×）。若未来强需求去
  Python/PyTorch，先解决文本基线/int8 或 fp32、扩大回归，并仅以 `http TTS + go ASR` 非关键
  小流量灰度、保留 FunASR 回滚；若必须与现网 FunASR 文本一致，暂不应切 Go；Go 与 sherpa-onnx
  ONNX 文本一致。

#### 更早二进制（2c1af85b… / 4d9e754c…）并发 / 默认 / 混合验证（历史；已清理）

**以下测试使用更早二进制**（SIMD `2c1af85b…d7142`、default `4d9e754c…0523`），
**不是更早 `1b49cb35…` / `23c6f05e…`、`511a91c9…` / `83af9c95…`、`1ef1d24b…` / `fd1c5e71…`、`02f2df2c…` / `98a5e5c4…`、上一版 `f6fe39b4…` / `0c3a097c…`，也不是最新 `4eee82f6…` / `f024f404…`**；仅作历史参考。
该版本的完整 Wyoming 串行预览（阶段六）为：TTS `。` 0.522s、v00 1.915s、流式 2.314s；
ASR 2s 1.068s（RTF 0.534）、13.6s 6.757s（RTF 0.497）、42s 21.103s（RTF 0.502）；峰值 RSS
1.992/2.387/3.120/3.409GB；FAILURES 0（保留为阶段六历史）。同预览端口/settings、
`GOMEMLIMIT=3GiB GOMAXPROCS=4`、双 go/int8/VAD；0.2s 采样监控 VmHWM 与 `MemAvailable`
（<1GB 立即停止；实际最低 **3.62GB**（默认 42s；SIMD 42s+TTS 为 3.93GB），未触发）。完整记录见
`/root/n150/work/n150-concurrency-phase6.md`。

| 场景 | 请求/结果 | 峰值 / 最低 available |
|---|---|---:|
| SIMD 并发 2 TTS + 2 ASR | 同时：TTS 短句 **1.026s**（2252 帧）；TTS v00 `/api/tts/stream` **4.047s**（90112B）；ASR 2s #1 **4.473s**、#2 **2.301s**（均 `开饭时间`）；墙钟 **4.476s** | VmHWM **2394.7MB**；最低 avail **4570.3MB** |
| SIMD 42s ASR + 短 TTS | 同时：ASR 42s **18.654s**，198 字 = 3× 标准文案逐字一致；TTS 短句 **0.906s**（2252 帧）；墙钟 **18.657s** | VmHWM **3044.7MB**；最低 avail **3928.8MB** |
| 默认构建（无 SIMD，顺序） | TTS 短句 **2.144s**（2252 帧）；ASR 2s **1.534s**（`开饭时间`）；TTS v00 **8.231s**（45056 帧 / 90156B）；ASR 42s **33.260s**（198 字匹配） | VmHWM **3405.9MB**；最低 avail **3617.7MB** |
| 混合 go TTS + http ASR | TTS 短句 0.644s（2252 帧）；ASR 2s 0.551s；FunASR 文本 **`开放时间`** | VmHWM **707.3MB**；最低 avail **6275.3MB** |
| 混合 http TTS + go ASR | TTS 短句 0.200s（2252 帧）；ASR 2s 1.925s（`开饭时间`） | VmHWM **1068.5MB**；最低 avail **5911.0MB** |

- 所有请求 200，无 OOM/重启/danger；未发现 bridge 协议、锁或初始化 bug。新 tap/SIMD ASR 在并发
  下稳定；TTS/ASR 各自串行、两者可并行。
- **ASR 文本差异仍复现**：2s `zh_2s.wav`，FunASR HTTP=`开放时间`，纯 Go int8=`开饭时间`；
  混合/回滚 ASR 时文本会变化，切前必须语料回归。**第八阶段 QA 已核实**：`开放时间` vs `开饭时间`
  是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug；Go 与 sherpa 一致（见 [QA.md](../../../stt/sensevoice/QA.md)）。
- 默认构建无 SIMD 正确（短句/v00/2s/42s 均匹配），但 TTS 明显慢于 SIMD（该更早版本：短句 2.144s vs
  0.522s、v00 8.231s vs 1.915s）；可作回退候选，不适合实时 TTS。
- 更早 SIMD 42s+TTS 并发 18.65s（RTF≈0.44），较早 `8d7e…` 版为 27.7s；不同 SHA/构建，不作同构建
  加速比。本轮并发脚本未单独复测该更早版本 42s 串行；完整 Wyoming 串行 42s 为 21.103s（阶段六另一轮）。
- 未测试：多路 42s、42s + v00、与其它 Python 重负载并发、生产切换/回滚演练。
- 清理/生产：每轮 kill 实际预览 PID（3417/3478/3529/3586），`11300/17860` 关闭；生产 PID
  98/90/91 未变，三服务 active；生产 `/` 200（53020B）、`/api/settings` 200；生产 settings
  SHA256 仍为 `6a4674c3…0fcca1684`；无 OOM；未创建/修改 unit，未切生产。
- **go/no-go 建议（基于更早二进制；历史；最新结论见 §7 与上一版回归）**：当时 ASR 可有条件
  go（先混合 `http TTS + go ASR`、先做语料回归、保留 FunASR 回滚、加 memory 限制）；**第八阶段
  回归后已收紧为 ASR 当前 no-go 切生产**；TTS no-go；不建议整体切双 go。详见
  `n150-concurrency-phase6.md` 与 `n150-asr-regression.md`。

#### 更早二进制（8d7ec91d… / 0c5af709…）的就绪/并发/默认/混合验证（非生产，已清理；历史）

**以下测试使用更早预览二进制**：SIMD `8d7ec91d…9132a`、default `0c5af709…c1775c`；
不是 `2c1af85b…`/`4d9e754c…`，也不是更早 `1b49cb35…`/`23c6f05e…`、`511a91c9…`/`83af9c95…`、`1ef1d24b…`/`fd1c5e71…`、`02f2df2c…`/`98a5e5c4…`、上一版 `f6fe39b4…`/`0c3a097c…` 或最新 `4eee82f6…`/`f024f404…`，仅作历史参考。
同预览端口/settings、`GOMEMLIMIT=3GiB GOMAXPROCS=4`，双 go/int8/VAD；0.2s 采样监控 VmHWM 与
`MemAvailable`（<1GB 立即停止，实际最低 4.74GB，未触发）。完整记录见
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
  返回 **`开饭时间`**。**第八阶段 QA 已核实为 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go
  前端/int8 bug；Go 与 sherpa 一致（见 [QA.md](../../../stt/sensevoice/QA.md)）**。混合/回滚 ASR 时
  文本会变化，切 ASR 前必须做生产语料 CER/WER/关键词回归。
- 默认构建无 SIMD 正确（TTS/ASR 文本与帧数/WAV 均符合），但 TTS 明显慢于 SIMD（该更早版本：
  短句 2.056s vs 0.565s；v00 8.556s vs 1.980s）；可作 SIMD 不兼容时的回退候选，不适合实时 TTS。
- 混合后端两个方向均可用且内存低（0.87–1.09GB vs 双 go 2.4–3.0GB）；但 ASR HTTP 与 go 的
  2s 文本差异、TTS 性能仍限制直接切生产。
- 未测试：多路 42s、42s + v00、与其它 Python 重负载并发、生产切换/回滚演练。
- 清理/生产：每轮 kill 实际预览 PID（2943/3006/3060/3142），`11300/17860` 关闭；生产 PID
  98/90/91 未变，三服务 active；生产 `/` 200（53020B）、`/api/settings` 200；生产 settings
  SHA256 仍为 `6a4674c3…0fcca1684`；无 OOM；未创建/修改 unit，未切生产。

## 6. 部署与生效步骤（计划）

> 前提：先完成 §7 验收；N150 最新非生产预览已完成（ASR 本轮 0.903/5.823/19.298s、RTF≈0.43–0.46，仍约实时但慢于 FunASR/sherpa；TTS v00 1.317s、RTF≈1.29，仍约 1.3x 实时，不要写已实时；B 方案本机 v00 完整 417.6ms，N150 v00 较上一版 1.432s 约 −8%），TTS 仍是切生产的主要门槛，**暂不切生产**；**ASR 五语种回归后当前建议 no-go 切生产**（`en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 3.7–4.4×）；若未来强需求去 Python/PyTorch，先定文本基线/int8 或 fp32、扩大回归，并仅以混合 `http TTS + go ASR` 小流量灰度、保留 FunASR 回滚；TTS 变体 A/B/C/D/E 当前默认最优，不改默认/不为 N150 特化；TTS no-go、不整体切双 go；**用户选 B（安全小优化、不做 INT8/汇编）**；仅在验收通过并完成生产切换/回滚演练后才切。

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
   - N150 最新预览（最新 SIMD `4eee82f6…`）：2s/13.6s/42s（int8 + VAD，42s 串行 **19.298s**、峰值
     **3.366GB**，无 OOM；TTS v00 后 1.971GB、流式后 2.405GB、13.6s 后 3.083GB；双后端已加载）。
   - **上一版 `f6fe39b4…`**：阶段十一 42s 20.273s/3.406GB；TTS v00 1.983GB、流式 2.390GB、13.6s 3.120GB。
     **更早 `02f2df2c…`**：阶段十 42s 21.083s/3.404GB；TTS v00 1.998/2.380/3.118GB。**更早 `511a91c9…`**：
     五语种回归/混合实测（含 13.6s Go ASR）`http TTS + go ASR` 峰值 **2.9751GB**/最低 avail **3.8905GB**；
     `go TTS + http ASR` 峰值 **1.1529GB**/最低 avail **5.7122GB**；无 OOM；回滚备份
     `/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）。**更早
     `1b49cb35…` / `23c6f05e…`** 并发实测：2 TTS + 2 ASR 峰值 2.3979GB/avail 4.4580GB；42s ASR + 短 TTS
     峰值 3.0316GB/avail 3.8212GB；默认构建 42s 峰值 3.3951GB/avail 3.5221GB；均无 OOM/重启。**最新
     二进制（`4eee82f6…`）未重复语料/混合/并发/变体；最新默认 `f024f404…` 未 N150 实测**。更早
     `2c1a…`/`8d7e…` 历史见 §5.1。
   - TTS-only 变体 A/B/C/D/E：TTS-only 峰值 1.69–2.11GB、最低 avail 4669–5074MB、无 OOM。
   - 切生产前仍需生产切换/回滚演练、最新二进制并发/默认/混合/语料复测、多路 42s / 42s+v00 / 与其它
     Python 重负载并发、更高负载/更长音频；若未来切 ASR 先混合 `http TTS + go ASR` 并保留 FunASR
     回滚；ASR 长短音频安全边界与 VAD 质量需用生产语料回归。
2. **TTS 性能**：**B 方案低风险优化（第十二阶段，已落地；用户选 B，不做 INT8/汇编）**：
   （a）同类型 Cast/单输入 Concat 清理：`internal/optimize/noop_cast.go`（`eliminateNoopCast`），pipeline
   在 `fold_constants` 后新增 `eliminate_noop_cast`；保守静态类型推断，仅删除源/目标类型相同且非图输出的
   Cast、单输入 Concat；异类型/类型未知/图输出保留；测试 `internal/optimize/noop_cast_test.go`。TTS 静态
   扫描约 **303 个同类型 Cast、1 个单输入 Concat**，**实际删除数量未单独统计（不要写“删了 303 个”为实测）**。
   （b）Pad 并行：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为
   `forEachRangeParallel(len(out), workers, ...)` 按输出区间并行；`padParallelMin=2048`；
   `activeActConfig.ParallelOpsWorkers()` 优先否则 `GOMAXPROCS`；`UseParallelOps=false` 串行；
   constant/reflect/edge、负 pads、constant 非零预填充覆盖；测试 `internal/ops/pad_parallel_test.go`（并行 vs
   串行逐位一致、关并行回退；定向 `-race` 通过）；TTS 154 个 Pad v00 串行 **18.22ms** → 并行 **9.68ms**；
   ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。
   （c）非 same-shape `binaryOp.func4` **未改**：v00 124 次/累计 2.59ms（约 0.6%），短句 248 次/1.79ms；
   降阈值收益 <0.5%，停止。（d）共享 bias 广播已在 `289a271`（每行 low/high 合并，5x16 每 tile 10→5 次），
   本轮无新内核改动；5x16 Broadcast ~10% 主要是 A 权重广播，6x16 更慢已停。
   **本机最后（含折叠 + noop + Pad）**：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms，仅 folding
   438.6ms；harness 366–413ms）、短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建
   v00 **3.638–3.735s**、短句 1.098–1.107s、`a。` 1.198–1.249s；maxAbs v00 **3.69921e-6** / 短句
   **7.74162e-8** / `a。` **7.31088e-8**，默认 maxAbs 8.769e-6 / 7.497e-8 / 6.729e-8；与优化前 Go
   **bit-identical**、与 ORT maxAbs 仍 **3.69921e-6**。**B 方案已到上限（第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览；当前 v00 本机 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）。** 旧 profile 仍标记为 TTS 第八阶段（未重跑）。
   **第十三阶段（B 扩展实测，未保留、已全部回滚；无新代码/新二进制；HEAD `a57ed14`；无新 N150 预览）**：
   可复用 worker 池（临时实现）未达保留阈值：当前 v00 profile wall 428.96ms、CPU 1.02s、平均约 **2.38 核**
   （宿主有其他负载；安静时 2.57–2.7，N150 2.74）；ABBA v00 baseline 405.49/405.74/380.75/380.77/386.58/383.20
   中位 **384.9ms** vs 池化 394.48/411.31/362.23/400.39/389.89/373.76 中位 **392.2ms**（**慢约 1.9%，未达
   ≥3%**）；短句中位 142.2→136.1ms 含 201.9ms 离群；完整日志 403.16→419.31ms 未更快；不采用。**K=11/7
   完全展开**（未改代码）微基准 K=11 0.5–1.5%、K=7 2.5%，整体 v00 预计 **<1%**，增加 icache 压力，不采用。
   **B 扩展上限**：当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、
   默认 v00 **3.842s**；maxAbs 不变；约束下继续安全小优化预期 **<1–2%**；**B 方案已到上限**；已排除 worker 池、
   K=11/7 全展开、非 same-shape binary（2.6ms/0.6%）、bias 广播、Pad 并行、5x16/4 行/窄尾/阈值/GOAMD64、K=5、
   PGO、SDP 裁剪；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速只能 A（INT8+VNNI/汇编，质量风险）或
   C++/ORT；维持 TTS no-go、ASR 当前 no-go 切生产；生产仍 Python、未切。
   **N150 最新预览（最新 SIMD `4eee82f6…`）**：`"。"` **0.424s**、v00 **1.317s**（1.022s 音频，
   **RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，约 −8%）、流式输入 **1.446s**；**本机 B 方案
   收益与 N150 不同步，不要写 N150 因 B 方案显著变快**。**TTS 仍是切生产的主要门槛；TTS no-go
   （保留现网 Python，等 RTF≈1.0 以内再评估）**。**与现网 Python 同模型对比**：N150 Python `melo-tts-api`
   （sherpa-onnx C++/ORT，`MELO_THREADS=4`）加载同一 `model.onnx`（sha256 `bf30582e…ad86d`），
   TTS `"。"` **0.179s**、v00 **0.696s（RTF≈0.68，实时）**；Go 最新 0.424/1.317s 仍慢于 Python，
   不是不同模型。**ASR 本轮 0.903/5.823/19.298s（RTF 0.452/0.428/0.459），文本全匹配，仍约实时但慢于
   FunASR/sherpa；五语种回归后当前建议 no-go 切生产**（见第 4 项）。**最新默认二进制** `f024f404…`
   未 N150 实测；**上一版 `f6fe39b4…`** 完成第十一阶段预览（0.435/1.432/1.421；ASR 0.931/6.131/20.273）；
   **更早 `02f2df2c…`** 完成第十阶段预览（0.455/1.411/1.477；ASR 0.944/7.027/21.083）；**更早
   `1ef1d24b…`** 完成第九阶段完整 Wyoming（0.461/1.444/1.505；ASR 0.934/6.104/20.380）；**`511a91c9…`**
   完成五语种回归/混合/回滚准备；**`1b49cb35…`** 完成并发/默认/混合（默认 `23c6f05e…`：TTS 短 1.999s /
   v00 8.031s、ASR 2s 1.546s、42s 32.836s）；**最新二进制未重复语料/混合/并发/变体**；仍缺生产切换/回滚
   演练与更高并发/多路长音频。**N150 TTS 变体 A/B/C/D/E（干净 `3d98c26` 副本；变体测试时当前默认
   `1ef1d24b…`；已清理）**：当前默认（窄尾 false/5 行 true/阈值 500k/GOAMD64=v1）仍最好/并列最好；
   相对干净 base A 窄尾 v00 +0.8%、B 4 行 +6.3%、C 并行阈值 200k +0.2%、D GOAMD64=v3 +2.2%、E A+C +1.3%；
   相对当前默认 A/C/E v00 慢 0.5–1.6%、短句差 −0.6%~+0.8%（噪声级）；B 明确慢 6.3%、D 无稳定收益；
   **不改默认/不为 N150 特化**；热态当前默认 `。` 0.4880/0.4668s、v00 1.5269/1.4924s（同轮 lead
   0.461/1.444），干净 base 0.4991/0.4684s、1.5316/1.4977s；记录见
   `/root/n150/work/n150-tts-variants-phase9.md`（未入库）；**最新 `4eee82f6…` 未重复变体测试**。
   **剩余**：仅非 same-shape `binaryOp.func4`（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受
   寄存器限制，6x16 更慢已停）；**INT8/汇编未选（用户选 B）**；报告归档
   [TTS_GRAPH_ANALYSIS](../../../docs/TTS_GRAPH_ANALYSIS.zh-CN.md)（60.94 GFLOPs、decoder 94.1%、
   K11+7+3 91.2%、唯一 2x 路径为 decoder INT8 W8A8、质量风险高）。旧 profile（TTS 第八阶段，未重跑）：
   `conv1dTap5x16F32` 61.47% flat/72.48% cum、BroadcastFloat32x8 10.09%、Pad 3.67%、StoreSlice 3.67%、
   microKernel4x16 1.83%、binaryOp.func4 0.92–1.83%、3x16/4x16 各 0.92%、Load 1.83%、
   ConvTranspose+col2im ~1.8%；平均 2.05–2.61 核（宿主受干扰；N150 2.74）。
3. **磁盘**：3.5G 可用；只上传 int8 ASR（240MB）+ 二进制（~20MB）；不要把 fp32 895MB、Go
   工具链（若可避免）、整个 `GOMODCACHE`/源码留在 N150。
4. **ASR 质量/文本差异/QA/五语种回归**：int8 可能退化；`stt/sensevoice` 与 FunASR 管线不同。**已核实**：
   N150 生产 `/opt/tts/bin/python` 的 sherpa-onnx 2.0.4（C++/ORT，4 线程，同一 `model.int8.onnx` +
   tokens）`zh_2s.wav` → **`开饭时间`**、13.6s → 标准 66 rune，与 Go 一致；本机 Go fp32 对 2s 也
   `开饭时间`。**`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go
   前端/int8 bug**；Go 与 sherpa C++ 文本一致。sherpa C++ N150 4 线程：2s **0.144–0.154s**、13.6s
   **0.889–0.970s**；Go 最新 2s **0.903s**（此前 0.934–0.979s）、13.6s **5.823s**（此前 6.104–6.308s），
   仍明显慢于 sherpa（此前约 **6–6.6×**；倍率随轮次/热态波动）；N150 支持 AVX-VNNI 但 Go 1.26 archsimd
   无可用的 uint8×int8 VNNI 封装，纯 Go 约束下内核已接近上限，**不再重构 matmul 内核**。Python FunASR：
   2s 首次 2.834s（含懒加载；`开放时间`）、13.6s 1.429s、42s 4.729s（RTF≈0.11）；Go 最新 2s 0.903s、
   13.6s 5.823s、42s 19.298s（RTF≈0.459），文本全匹配。**N150 五语种回归（更早 `511a91c9…`；非最新
   `4eee82f6…`）**：7 个 WAV（`zh/en/ja/ko/yue` + `zh_2s`/`zh_13_6s`，上传 `/tmp/asr-regression/`，
   未覆盖模型目录），FunASR HTTP 8001 vs 纯 Go 混合预览 `http TTS + go ASR`：**3/7 相同、4/7 不同**。
   `zh.wav` 两者均 `开饭时间早上九点至下午五点`（同）；`en.wav` FunASR `gold` vs Go int8 `code`（int8
   退化，明确差异）；`ja.wav` 有差异（此前 fp32/Go 同样）；`ko.wav` FunASR 词内空格异常 vs Go 正常；
   `yue.wav` 同；`zh_2s.wav` FunASR `开放时间` vs Go `开饭时间`（管线差异）；`zh_13_6s.wav` 同（66 字）。
   耗时：FunASR 0.262–1.517s、Go 1.026–5.662s（Go 稳态慢 **3.7–4.4×**；FunASR 服务已运行、非真正冷启动；
   Go 首次 1.058s/warm 1.026s）。**不是 CER/WER 评测，样本仅 7 条，不能推断整体质量**。混合：
   `http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s（`开饭时间`）、VmHWM 2,975.1MB / 最低
   avail 3,890.5MB（含 13.6s Go ASR）；`go TTS + http ASR` TTS 短 0.558s / v00 1.624s、ASR 0.492s
   （`开放时间`）、HWM 1,152.9MB / avail 5,712.2MB；两方向可用、无 OOM/重启。本机 QA：`test_wavs` 5 个
   样本 fp32/int8 一致（en 已知 `gold`→`code`）；原始 `Recognizer` 对 2s 数字静音输出 `그`（三路一致），
   `LongTranscriber` 静音返回空文本；42s 分段本地 5 段/198 rune、VmHWM 2,975.8MB、5.490s（宿主有 TTS
   干扰，仅参照）；N150 2s/13.6s/42s 文本全匹配。详见 [QA.md](../../../stt/sensevoice/QA.md)。**基于
   五语种回归，tts-analysis 更新：ASR 当前建议 no-go 切生产**（仅强需求去 Python/PyTorch 依赖时以
   `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，并先扩大语料回归/定文本基线）；**不整体切
   双 go；TTS no-go**；当前尚未切生产。
5. **格式**：go ASR 仅 16k mono 16-bit；UI 非 WAV/非 16k 仍依赖 ffmpeg（N150 需保留 ffmpeg）；
   Wyoming 上游若发 44.1k/立体声会报错。
6. **两后端同时加载/并发**：短句本机约 1.9–2.3GB；N150 最新预览整进程峰值：TTS v00 后约 1.971GB、
   流式后约 2.405GB、13.6s 后约 3.083GB、42s 串行后约 3.366GB；**上一版 `f6fe39b4…`** 1.983/2.390/
   3.120/3.406GB；**更早 `02f2df2c…`** 1.998/2.380/3.118/3.404GB；**`511a91c9…`** 混合峰值
   2.9751GB/1.1529GB；**`1b49cb35…`** 并发 2 TTS+2 ASR 2.3979GB、42s+短 TTS 3.0316GB、默认 42s
   3.3951GB（最低 avail 3.5221–4.4580GB），均无 OOM。**最新二进制未重复语料/混合/并发/变体测试**。
   N150 还要留系统/回滚 Python 服务余量。`GOMEMLIMIT` 是软限制不是硬上限；务必配合 cgroup
   `MemoryHigh/MemoryMax` 与监控。
7. **不在 N150 上并发跑其它模型测试/长音频**；先单后端、后双后端、串行验证。
8. **验收建议（最低）**：N150 已完成最新二进制（`4eee82f6…`）非生产预览（2s/13.6s/42s ASR 全匹配、
   TTS、完整 Wyoming）；TTS 变体 A/B/C/D/E 已测（当前默认最优，不改默认/不为 N150 特化；
   **最新 `4eee82f6…` 未重复变体**）；**上一版 `f6fe39b4…`** 已完成第十一阶段预览；**更早 `02f2df2c…`**
   完成第十阶段预览；**更早 `1ef1d24b…`** 已完成第九阶段完整 Wyoming；**更早 `511a91c9…`** 已完成 ASR
   五语种回归、混合后端、回滚备份/命令准备；**更早 `1b49cb35…` / `23c6f05e…`** 已完成默认构建、
   2TTS+2ASR 并发、42s+短 TTS 并发、两个混合后端；**最新二进制未重复语料/混合/并发，最新默认
   `f024f404…` 未 N150 实测**。切生产前仍需：生产切换/回滚演练、最新二进制并发/默认/混合/语料复测、
   多路 42s/更高并发、完整单二进制非 WAV 上传、TTS 性能达标评估、ASR 生产语料回归；记录 N150 实测
   RTF/耗时后再决定。**当前建议：不整体切双 go；TTS no-go（保留现网 Python，等 RTF≈1.0 以内再评估）；
   ASR 当前建议 no-go 切生产**——`en gold→code`、`ja/ko/zh_2s` 差异、Go 稳态慢 FunASR 3.7–4.4×；仅若
   业务强需求去 Python/PyTorch 依赖，以 `http TTS + go ASR` 非关键小流量灰度、保留 FunASR 回滚，并先
   扩大语料回归/定文本基线。**用户选 B（安全小优化、不做 INT8/汇编）**；**B 方案已到上限（安全小优化预期 <1–2%；B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览）。**
   **回滚触发条件**：OOM/重启循环、ASR 文本回归失败、TTS 超时/体验下降、available 持续 <1GB、
   settings 被修改。当前未切生产、未做生产切换/回滚演练。回滚备份 `/root/n150-backup-phase8/` 六项
   sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `n150-asr-regression.md` §4.2
   （未入库；未执行任何 systemctl 改动）。

## 8. N150 执行前检查清单（勾选）

- [ ] 已备份 `wyoming-bridge.service`、`settings.json`、旧 binary sha；确认 Python 服务 active
- [x] 已构建默认 + SIMD 二进制；`file`/`sha256sum` 已记录；最新 SIMD `4eee82f6…` 完成完整 Wyoming，最新默认 `f024f404…` 未 N150 实测；上一版 SIMD `f6fe39b4…` 完成第十一阶段预览、默认 `0c3a097c…` 未单独 N150 实测；更早 SIMD `02f2df2c…` 完成第十阶段预览、`1ef1d24b…` 完成第九阶段完整 Wyoming、`511a91c9…` 完成五语种回归/混合/回滚准备，`1b49cb35…` 完成并发/默认/混合；`2c1a…`/`8d7e…` 历史亦已验证
- [x] 已上传默认 + SIMD 二进制到 `/opt/light-tts/wyoming-bridge-purego/`（新增目录），未覆盖旧目录
- [x] `/opt/light-tts/models/vits-melo-tts-zh_en` 七个文件 `sha256sum -c` 通过
- [x] `/opt/asr-go/models/sensevoice/{model.int8.onnx,tokens.txt,vad/silero_vad.onnx}` 校验通过；测试 WAV 已上传
- [x] N150 磁盘仍 ≥3G；没有上传 fp32 模型/Go 工具链/整份模块缓存
- [x] N150 预览端口 11300/17860 + 单独 settings 验证 `/api/tts` `"。"`、`/api/tts/stream`、
      `/api/asr` 2s WAV 成功（更早版本）；最新 SIMD `4eee82f6…` 重跑完整 Wyoming 协议（TTS `。` 0.424s / v00 1.317s / 流式 1.446s、
      ASR 2s 0.903s / 13.6s 5.823s / 42s 19.298s）通过；42s 峰值约 3.366GB、journal 无 OOM/重启；
      2s/13.6s/42s 文本全匹配，FAILURES 0
- [x] 验证期间生产 10300/7860 与 Python 服务仍正常；未改生产 settings
- [x] 明确 go ASR 长音频边界：默认 VAD ≤10s、int8；最新预览 2s/13.6s/42s 分段均已验证（42s 串行 19.298s/峰值 3.366GB；更早 `1b49cb35…` 并发 42s+TTS 17.360s/3.0316GB；更早 `23c6f05e…` 默认 42s 32.836s/3.3951GB）；`-vad=false` 不得用于长音频
- [x] （更早二进制 `511a91c9…`，非最新）ASR 五语种回归：7 个 WAV 3/7 相同、4/7 不同（`en gold→code`、`ja/ko/zh_2s` 差异；Go 稳态慢 FunASR 3.7–4.4×；非 CER/WER、仅 7 条）；混合 `http TTS + go ASR` TTS 短 0.175s / v00 0.797s、ASR 2s 1.026s、VmHWM 2.9751GB/avail 3.8905GB；`go TTS + http ASR` TTS 0.558s/1.624s、ASR 0.492s、HWM 1.1529GB/avail 5.7122GB；两方向可用无 OOM
- [x] 回滚准备：`/root/n150-backup-phase8/` 六项 sha OK（units/settings/旧 binary `717ba08b…e7c83`）；回滚命令在 `n150-asr-regression.md` §4.2（未入库；未执行任何 systemctl 改动）
- [x] （更早二进制 `1b49cb35…`/`23c6f05e…`，非最新）并发安全：2 TTS+2 ASR 同时（墙钟 4.286s，峰值 2.3979GB，最低 avail 4.4580GB）、42s ASR+短 TTS 同时（墙钟 17.363s，峰值 3.0316GB，最低 avail 3.8212GB）；默认 42s 峰值 3.3951GB；均无 OOM/重启
- [x] （更早二进制）混合后端：go TTS+http ASR（0.592s/0.853s，`开放时间`）、http TTS+go ASR（0.284s/1.918s，`开饭时间`）均可用（峰值 0.71–1.09GB）；文本差异归因已核实（FunASR PyTorch vs sherpa ONNX 管线差异，不是 Go 前端/int8 bug；Go 与 sherpa 一致；[QA.md](../../../stt/sensevoice/QA.md)）；ASR 切换前仍需语料回归
- [x] QA/参照已核实：N150 sherpa-onnx 2.0.4 同一 `model.int8.onnx` 2s → `开饭时间`、13.6s 标准 66 rune，与 Go 一致；Go fp32 2s 也 `开饭时间`；sherpa C++ N150 4 线程 2s 0.144–0.154s、13.6s 0.889–0.970s，Go 最新 0.903s/5.823s（此前 0.934–0.979s/6.104–6.308s），仍明显慢于 sherpa（此前约 6–6.6×）；纯 Go 约束下不再重构 matmul 内核
- [x] 最新预览 SIMD v00 1.317s（RTF≈1.29，仍约 1.3x 实时，未实时；较上一版 1.432s 约 −8%，不要写 N150 因 B 方案显著变快）、短句 0.424s、流式 1.446s；ASR 2s 0.903s / 13.6s 5.823s / 42s 19.298s（RTF≈0.43–0.46）；与现网 Python 同模型对比：Python TTS v00 0.696s（RTF≈0.68）更快、Python ASR 42s 4.729s（RTF≈0.11）更快、sherpa C++ 更快；五语种回归后结论：**TTS no-go，ASR 当前 no-go 切生产（仅强需求去依赖时非关键小流量灰度、保留 FunASR 回滚），不整体切双 go；未切生产**
- [x] B 方案已到上限（第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览；当前 v00 本机 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）
- [x] B 方案低风险优化（第十二阶段，已落地）：同类型 Cast/单输入 Concat 清理（`internal/optimize/noop_cast.go`；pipeline `eliminate_noop_cast`；`noop_cast_test.go`；TTS 静态扫描约 303+1，实际删除数未单独统计）+ Pad 并行（`internal/ops/slice_pad_tile.go`；`padParallelMin=2048`；`pad_parallel_test.go`；154 Pads v00 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平；定向 `-race` 通过）；本机 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s；maxAbs v00 3.69921e-6 / 短句 7.74162e-8 / `a。` 7.31088e-8（默认 8.769e-6 / 7.497e-8 / 6.729e-8）；bit-identical、ORT maxAbs 仍 3.69921e-6；非 same-shape binary 未改（<1%）；共享 bias 广播 `289a271`；**B 方案已到上限（第十三阶段 B 扩展失败已回滚；安全小优化预期 <1–2%；不做 INT8/量化/汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；图分析 [TTS_GRAPH_ANALYSIS](../../../docs/TTS_GRAPH_ANALYSIS.zh-CN.md)
- [x] TTS 第九阶段（部分落地：K=5 展开 + bias 广播 low/high 合并）：本机 455/487/450ms（host 波动，无明确可复现提升）、N150 v00 1.411s（上一版，非最新）；**Pad 并行已落地（第十二阶段，见上）**；GOAMD64=v3/窄尾/4 行/并行阈值无净收益
- [x] TTS 构建变体（干净 `3d98c26` 副本；变体测试时当前默认 `1ef1d24b…`）：A 窄尾/B 4 行/C 并行阈值 200k/D GOAMD64=v3/E=A+C；全部 200、`。`/v00 帧数正确；A/C/E v00 +0.2~+1.3%、B +6.3%、D +2.2%；当前默认 v00 仍最好/并列最好，**不改默认/不为 N150 特化**；TTS-only VmHWM 1.69–2.11GB、avail 4669–5074MB，无 OOM；**最新 `4eee82f6…` 未重复变体测试**
- [x] 第十三阶段 B 扩展失败实验（worker 池、K=11/7 全展开）均未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览；HEAD `a57ed14`、写文档前工作树干净；最新 N150 仍 `4eee82f6…`（TTS v00 1.317s/RTF≈1.29、短句 0.424s、流式 1.446s；ASR 0.903/5.823/19.298s）；当前 v00 本机 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；**B 方案已到上限（约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；TTS no-go、ASR 当前 no-go 切生产；生产仍 Python、未切
- [ ] 已做一次生产切换与回滚演练（最新预览、TTS 变体、B 方案、图优化、ASR 回归、混合、备份/清单已完成；仍未切生产、未执行生产切换/回滚）
- [ ] 未切生产：go unit 尚未安装为 `wyoming-bridge.service`；当前生产仍为 HTTP 后端

## 9. 文件

- `wyoming-bridge-http.service`：现网 HTTP 基线（旧 binary + FunASR/MeloTTS；用于备份/回滚参考）
- `wyoming-bridge-go.service`：纯 Go 双后端候选（生产端口 10300/7860；验收后才安装为
  `wyoming-bridge.service`）
- `wyoming-bridge-go-preview.service`：备用端口 11300/17860 预览（loopback，独立 settings，低内存上限）
- `asr-models.sha256`、`tts-models.sha256`：模型文件校验清单
- 本 README
