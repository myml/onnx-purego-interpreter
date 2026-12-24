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
- 参考（第三阶段最新值）：本机单 TTS `"。"` 默认构建约 1.14s、SIMD 约 0.346s；v00 默认 3.81s、SIMD 0.977s（见
  `tts/melotts/README.md`）。上表联合烟测采集于 VAD/ConvTranspose 接入前的阶段，耗时可能偏保守。

### 5.1 N150 非生产预览实测（已执行；2026-12-24）

环境：N150 `speech-test`（4 核 Intel N150，AVX2/FMA），SIMD 二进制
`/opt/light-tts/wyoming-bridge-purego/wyoming-bridge-simd`，双 go 后端、int8 ASR、Silero VAD，
`GOMEMLIMIT=2GiB GOMAXPROCS=4`，监听 11300/17860，独立预览 settings；现网 10300/7860 与
Python 服务保持运行。

| 项目 | 结果 |
|---|---|
| UI `/` / `/api/settings` | 200 / 53020B；settings 正常 |
| TTS `/api/tts` `"。"`（默认 silence_scale=0.2） | **0.691s**，2252 帧，4548B WAV |
| TTS `/api/tts` `你好世界。`（v00） | **2.493s**，45056 帧，90156B WAV |
| TTS `/api/tts/stream` `"。"` | **0.687s**，4504B raw PCM，44100/16-bit/mono |
| ASR 2s 16k WAV（int8） | **5.035s**，`{"text":"开饭时间"}` |
| ASR 13.6s（VAD 分段，int8） | **33.927s**，文本与预期标准文案逐字一致 |
| 进程峰值 RSS（VmHWM） | 短句/2s 约 **2.03GB**；13.6s 后约 **2.67GiB**（2,796,608 kB），无 OOM |
| Wyoming `describe`（11300） | 返回 `info`（version 1.12.0） |
| 预览停止后 | 11300/17860 关闭；生产 10300/7860、三个 systemd 服务 active；生产 HTTP 200；未改生产 settings |

相对本机（4 vCPU 开发机）N150 约慢 **2–2.5x**：SIMD TTS v00 0.977s→2.493s、短句
0.346s→0.691s、ASR 2s 约 2.06s→5.035s、13.6s 13.96s→33.927s。**N150 上 TTS/ASR 仍各约
2.4–2.5x 实时**（尚未达到实时替代现网的门槛）；SIMD 候选在 N150 运行正常，无 SIGILL。
- 预览未验证项：42s 长音频在 N150（本机 int8 分段 40.9s/2.98GB，N150 预计更久）；
  完整 Wyoming 逐事件合成/识别；生产切换与回滚演练。
- 预览产物保留在新目录，便于后续复测；轮询/上传/测试脚本在开发机 `/root/n150/work`（未入仓库）。

## 6. 部署与生效步骤（计划）

> 前提：先完成 §7 验收；**未在 N150 实测前不要切生产**。全程保留 HTTP 基线与回滚。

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

## 7. 风险与验收门槛（N150 实测前不切）

1. **内存（最关键）**：N150 8GB，约 6.7GB available。纯 Go 双后端本机短句峰值约 1.9–2.3GB。
   **已接入 `stt/vad` 分段**（默认 ≤10s、Silero VAD + 能量回退；`-vad-max-seconds` 可改，建议 8–10s）：
   本机 int8 实测 13.6s 分段峰值 2.68GB、42s 分段峰值 2.98GB（整段 int8 为 9.78GB）；42s 分段
   文本与整段逐字一致。长音频仍应使用 int8 + VAD + `GOMEMLIMIT`/systemd `MemoryHigh/MemoryMax`，
   不要与其它模型并发；fp32 长音频分段未实测（默认 10s 单段推算 4–5GB，8GB 机器不建议）。
   - 可直接用纯 Go 双后端做预览；切生产前仍需 N150 实测 42s/int8 与 TTS 并发内存、无 OOM。
   - 仍可只切 TTS（保留 ASR HTTP 回滚）；长音频安全边界与 VAD 质量需用生产语料回归。
2. **TTS 性能**：本机最新（2026-12-24 第三阶段）`"。"` 默认 1.14s / SIMD 0.346s；v00 `你好世界。`
   默认 3.81s / SIMD 0.977s（本机 SIMD 约 RTF 0.96，接近实时；默认约 3.7x）。**N150 预览实测（SIMD）
   v00 2.493s、短句 0.691s，约 2.4x 实时**；仍不建议直接替代现网实时服务，先异步/低并发/短句；
   需进一步优化微内核/数据布局或以 N150 实测为准。
3. **磁盘**：3.5G 可用；只上传 int8 ASR（240MB）+ 二进制（~20MB）；不要把 fp32 895MB、Go
   工具链（若可避免）、整个 `GOMODCACHE`/源码留在 N150。
4. **ASR 质量**：int8 可能退化；`stt/sensevoice` 与 FunASR 解码/后处理不同；切前用生产语料
   对比 CER/WER 与标点/数字行为（当前 ITN=false、Language=auto 与现网对齐）。
5. **格式**：go ASR 仅 16k mono 16-bit；UI 非 WAV/非 16k 仍依赖 ffmpeg（N150 需保留 ffmpeg）；
   Wyoming 上游若发 44.1k/立体声会报错。
6. **两后端同时加载**：短句本机约 1.9–2.3GB；N150 还要留系统/回滚 Python 服务余量。`GOMEMLIMIT`
   是软限制不是硬上限；务必配合 cgroup `MemoryHigh/MemoryMax` 与监控。
7. **不在 N150 上并发跑其它模型测试/长音频**；先单后端、后双后端、串行验证。
8. **验收建议（最低）**：N150 上默认构建与 SIMD 候选各做一次：短 TTS（`"。"`）/2s ASR 端到端、
   UI `/api/tts`、`/api/tts/stream`、`/api/asr`、Wyoming 基本握手、峰值 RSS、无 OOM/重启、回滚
   演练；记录 N150 实测 RTF/耗时后再决定是否切生产。

## 8. N150 执行前检查清单（勾选）

- [ ] 已备份 `wyoming-bridge.service`、`settings.json`、旧 binary sha；确认 Python 服务 active
- [x] 已构建默认 +（可选）SIMD 二进制；`file`/`sha256sum` 已记录；**SIMD 已在 N150 预览验证**（无 SIGILL；默认二进制已上传但未单独实测）
- [x] 已上传默认 + SIMD 二进制到 `/opt/light-tts/wyoming-bridge-purego/`（新增目录），未覆盖旧目录
- [x] `/opt/light-tts/models/vits-melo-tts-zh_en` 七个文件 `sha256sum -c` 通过
- [x] `/opt/asr-go/models/sensevoice/{model.int8.onnx,tokens.txt,vad/silero_vad.onnx}` 校验通过；测试 WAV 已上传
- [x] N150 磁盘仍 ≥3G；没有上传 fp32 模型/Go 工具链/整份模块缓存
- [x] N150 预览端口 11300/17860 + 单独 settings 验证 `/api/tts` `"。"`、`/api/tts/stream`、
      `/api/asr` 2s WAV 成功；13.6s VAD 分段成功；`VmHWM`≈2.67GiB、journal 无 OOM/重启
- [x] 验证期间生产 10300/7860 与 Python 服务仍正常；未改生产 settings
- [x] 明确 go ASR 长音频边界：默认 VAD ≤10s、int8；N150 13.6s 分段已验证（42s 仅本机验证，N150 未测）；`-vad=false` 不得用于长音频
- [x] N150 实测 TTS SIMD v00 约 2.49s（约 2.4x 实时）；结论：**不直接替代实时 TTS，先异步/短句/低并发**
- [ ] 已做一次生产切换与回滚演练（预览已完成，但未切生产、未做生产回滚演练）
- [ ] 未切生产：go unit 尚未安装为 `wyoming-bridge.service`；当前生产仍为 HTTP 后端

## 9. 文件

- `wyoming-bridge-http.service`：现网 HTTP 基线（旧 binary + FunASR/MeloTTS；用于备份/回滚参考）
- `wyoming-bridge-go.service`：纯 Go 双后端候选（生产端口 10300/7860；验收后才安装为
  `wyoming-bridge.service`）
- `wyoming-bridge-go-preview.service`：备用端口 11300/17860 预览（loopback，独立 settings，低内存上限）
- `asr-models.sha256`、`tts-models.sha256`：模型文件校验清单
- 本 README
