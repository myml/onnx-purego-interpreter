# MeloTTS 纯 Go 运行时（`tts/melotts`）

本包用纯 Go 复刻 N150 当前 MeloTTS（`vits-melo-tts-zh_en`）的**文本前端 + ONNX 推理 + 后处理**，
不依赖 cgo、OpenFST C++、Python、jieba、BERT 或拼音库。ONNX 推理复用本仓库的
`onnx`/`tensor` 包。

> **最新（2026-12-25 第十七阶段）**：用户放开最热块汇编试用后，`conv1dTap5x16F32` 增加 AVX2+FMA Go 汇编（`conv1d_tap_amd64.s`，K=3/7/11，仅 SIMD 构建；默认纯 Go 回退）；asm vs Go 及 TTS 输出均逐位一致。本机 v00 ABBA 中位 **356.5→263.0ms（约 −26%）**；N150 v00 **0.737–0.777s**（上一版 1.198–1.226s，约 −38%）、短句 **0.209–0.211s**、三句 **16.05s/1445MB**；生产 TTS **0.224/0.761/0.864s**（v00 RTF≈0.745，首次快于实时），ASR **0.836/4.968/14.417s**，FAILURES 0，峰值 RSS 2.580GB。仅最热 5x16 试验，未做其他算子/ASR 汇编；正式质量评估与 ASR no-go 维持；默认构建不使用汇编。

> **最新（2026-12-25 第十六阶段）**：运行期 float32 缓冲区池已落地（`tensor/pool.go`、`Dense` 所有权/`SharesBuffer`、runtime 最后使用点归还、conv1d/binary/activation/Pad 接入；conv1d 输出零初始化以避免 VAD 小形状回归）。本机 v00 ABBA 中位 **361.7→336.5ms（约 −7%）**；N150 v00 **1.198–1.226s**、短句 **0.300–0.303s**、三句 **23.09s/1408MB**；生产完整测试 TTS **0.305/1.250/1.382s**、ASR **0.851/4.978/14.343s**、峰值 RSS **2.590GB**、FAILURES 0；音频 bit-identical、ORT maxAbs 3.69921e-6。TTS no-go、ASR 当前 no-go 结论维持；生产为试运行，Python 保留回滚。

> **最新（2026-12-24 第十五阶段）**：ONNX 内存规划（最后使用释放槽位）+ conv 列块细粒度并行已落地；N150 单跑三句 maxrss **3012→1465MB**（−51%），生产完整测试峰值 RSS **5.88→2.533GB**；本机 v00 ABBA 中位 **384.9→356.8ms（约 −7%）**、N150 v00 **1.221–1.229s**、短句 **0.311s**；音频仍与优化前 **bit-identical**、ORT maxAbs 仍 3.69921e-6。生产端口已按用户要求切纯 Go 试运行（TTS 0.316/1.279/1.389s，v00 RTF≈1.25 仍不实时；ASR 0.781/4.939/14.475s、峰值 2.533GB）；TTS/ASR 正式 no-go 结论维持，Python 保留回滚。新增 `internal/lowering/release_test.go`；旧阶段记录保留。

> **最新（2026-12-24 第十四阶段）**：移除默认未启用 Profiler 的逐节点 `runtime.ReadMemStats` 开销后，本机 `tts-e2e` v00 **419.0ms**、harness 390–420ms、短句 `。` **120.9–128.8ms**；N150 预览 TTS `。` **0.317s**、v00 **1.257s（RTF≈1.23，仍约 1.2x 实时）**、流式 1.379s；ASR 0.825/5.550/18.266s；maxAbs 仍 3.69921e-6 / 7.74162e-8 / 7.31088e-8，与优化前 Go 输出 **bit-identical**；SIMD `30f8f82c…a00353`、default `b31ce4b6…ff54d`；预览已停止、未切生产；TTS no-go、ASR 当前 no-go 维持。此前“B 已到上限”为第十三阶段结论，本轮 N150 profile 发现观察者开销，已修正；详见 CHANGELOG/MODEL_SPECIALIZATIONS。仍不做 INT8/量化/汇编（用户选 B）。

当前实现与 sherpa-onnx 2.0.4（N150 `/opt/light-tts/melo-tts-api/app.py` 的配置）对齐：

| 参数 | 默认值 |
|---|---|
| 模型 | `model.onnx`（FP32；`model.int8.onnx` 不使用） |
| 词表/发音 | `lexicon.txt`（195,828 条）、`tokens.txt`（112 token） |
| 规则 FST 顺序 | `date.fst` → `number.fst` → `phone.fst` → `new_heteronym.fst` |
| 采样率 | 44100 Hz（读取模型 metadata） |
| `noise_scale` / `noise_scale_w` | 0.667 / 0.8 |
| `length_scale` / `speed` | 1.0 / 1.0（`speed != 1` 时按 sherpa 语义覆盖为 `1/speed`） |
| `sid` | 1（`n_speakers==1` 时强制用 metadata `speaker_id`） |
| 句级处理 | 每句一次模型调用（等价 `max_num_sentences=1`） |
| `silence_scale` | 0.2（sherpa `GeneratedAudio::ScaleSilence`；1.0 关闭） |
| `add_blank` | 1（`New` 从模型 metadata 读取） |

模型目录中 `dict/`（jieba 词典）和 `model.int8.onnx` 不是纯 Go 路径的必需文件；当前
`sherpa-onnx` 的 `MeloTtsLexicon` 也不使用 `dict/`。运行时只需
`model.onnx`、`lexicon.txt`、`tokens.txt` 和 4 个规则 FST（共约 177MB）。

## 资产

以 N150 为准的目录：`/opt/light-tts/models/vits-melo-tts-zh_en`（本机副本：
`/root/n150/work/tts-model`）。包只读取文件，不写目录。

- `model.onnx`：170,429,550B，IR 8 / opset 18，输入
  `x` int64[1,L]、`x_lengths` int64[1]、`tones` int64[1,L]、`sid` int64[1]、
  `noise_scale`/`length_scale`/`noise_scale_w` float32[1]；输出 `y` float32[1,1,T]。
- `lexicon.txt`：`词 phone… tone…`；`tokens.txt`：音素/标点 ID。
- 4 个规则 FST：OpenFST `StdVectorFst`（`fsttype=vector`, `arctype=standard`）二进制；
  本包内置最小读取器与乘积图最短路，见 `fst.go`。

## 快速开始

```go
package main

import (
	"fmt"
	"os"

	"github.com/Kazuhito00/onnx-purego-interpreter/onnx"
	"github.com/Kazuhito00/onnx-purego-interpreter/tts/melotts"
)

func main() {
	const modelDir = "/root/n150/work/tts-model"

	// 可选：固定随机噪声，使同一 Session 的多次合成可复现。
	synth, err := melotts.New(modelDir,
		melotts.WithSessionOptions(onnx.WithRandomSeed(42)),
	)
	if err != nil {
		panic(err)
	}

	res, err := synth.Synthesize("你好，世界。")
	if err != nil {
		panic(err)
	}
	fmt.Printf("sr=%d samples=%d sentences=%d\n",
		res.SampleRate, len(res.Samples), len(res.Sentences))
	// res.Samples 为 44100Hz 单声道 float32（-1..1）；默认已做 silence_scale=0.2。
	// 需要交给 PCM16/WAV/Wyoming 时自行裁剪/量化为 int16。
	_ = os.Stdout
}
```

### 可复现 / 原始波形对比

- 固定随机：`New(dir, WithSessionOptions(onnx.WithRandomSeed(seed)))`，同一 Session 的每次
  `Run` 由仓库的 `onnx` 随机种子机制派生，可逐次复现。
- 关闭噪声：`Synthesize(text, WithSynthNoise(0, 0), WithSynthSilenceScale(1.0))`
  得到与模型 raw 输出同口径的确定性波形（`y` 直接不缩放；`T` 与句数仍与 sherpa 一致）。
- 与 sherpa 随机版对比时，**时长/样本数**必须一致（`samples = 512*sum(dur_ceil)`），
  波形不应逐样本比较（噪声不同）；用 log-mel 余弦/ASR 回读等指标，详见
  `/root/n150/work/tts-analysis.md`。
- `WithSynthSpeed` 会覆盖 `length_scale`（与 sherpa 一致）；只设 `WithSynthLengthScale`
  时按给定值使用。

### 句级流式（Web / Wyoming）

```go
err := synth.SynthesizeStream("第一句。第二句。", func(c melotts.Chunk) error {
	// c.Samples 是一句的 44100Hz float32 PCM；c.Final 表示最后一句。
	// 注意：回调在 Session 锁内执行，不要在这里再次调用 Synthesize/Stream；
	// 可复制 Samples 后异步发送。
	sendToClient(c.Samples, c.Final)
	return nil
})
```

- 模型本身按句生成，没有模型级流式；首段延迟 ≈ 第一句推理时间。
- 每个 `Chunk` 对应 `max_num_sentences=1` 的一次 `Process`（含该句的 `ScaleSilence`）。
- `emit` 返回非 nil 错误会中止后续句子并原样返回；空 `emit` 返回 `ErrNilEmit`。
- 整句 API 与流式 API 共用同一把互斥锁，串行使用 Session（`onnx.Session` 非并发安全）。

### 前端单独使用

```go
fe, err := melotts.NewFrontend(modelDir) // 不加载 model.onnx
sents, err := fe.Tokenize("你好，世界。")
// sents: 每句 Text/Phones/Tones/X/XTones；X 为已加 blank 的模型输入。
norm := fe.NormalizeText("今天是2026年12月24日。") // NFC + 规则 FST 后文本
```

`NewFrontend` 默认按 MeloTTS 的 `add_blank=1` 生成 `X/XTones`；`New` 会用模型 metadata
覆盖该开关。仅支持当前 MMS/词典路径；不带 BERT/jieba/多语言接口。

## Option / SynthOption

构造选项（`New` / `NewFrontend`）：

| Option | 说明 |
|---|---|
| `WithModelFile(path)` | 模型文件（默认 `model.onnx`）；可绝对路径 |
| `WithLexiconFile(path)` / `WithTokensFile(path)` | 覆盖词典/token 文件 |
| `WithRuleFSTs(names ...string)` | 覆盖规则 FST 与顺序；不传参数（空）禁用全部规则 |
| `WithNoise(scale, scaleW)` | 默认 `noise_scale`/`noise_scale_w`（0.667/0.8） |
| `WithLengthScale(v)` | 默认 `length_scale`（1.0） |
| `WithSpeed(v)` | 默认语速（1.0，必须 >0） |
| `WithSilenceScale(v)` | 默认静音压缩（0.2；1.0 不压缩） |
| `WithSpeakerID(id)` | 仅多说话人模型生效；本模型 `n_speakers=1` 时按 sherpa 使用 metadata `speaker_id=1` |
| `WithSessionOptions(opts ...onnx.SessionOption)` | 透传 `onnx` 选项（如 `onnx.WithRandomSeed`） |

单次覆盖（`Synthesize` / `SynthesizeStream`）：

`WithSynthSpeed`、`WithSynthLengthScale`、`WithSynthNoise`、`WithSynthSilenceScale`。
`SynthOption` 零值合法（如 `WithSynthNoise(0, 0)`、`WithSynthSilenceScale(1.0)`）。

## 前端行为（与 sherpa 2.0.4 对齐）

1. **NFC**（`golang.org/x/text/unicode/norm`）→ 依次执行 4 个规则 FST。
2. **小写 + 标点替换**：Unicode 简单小写；`：、；`→`,`，`。`→`.`，`？`→`?`，`！`→`!`。
3. **切词**：UTF-8 码点 → 连续 ASCII 合并成词、空格丢弃、标点单列；保留 C++ 的
   `MergeCharactersIntoWords` 规则（含德语/西语/法语变音与 `’` 特例）。
4. **PhraseMatcher**：对非 ASCII 字母/标点开头的 word 贪心尝试最多 10 个 word，
   取 lexicon 最长匹配；候选末字节不能是 ASCII 字母/标点。
5. **lexicon 查表**：整词 → token（标点，tone=0）→ 逐字符/逐字节回退；OOV 静默丢弃
   （与 sherpa 日志 `Ignore OOV` 对应）。`呣→母`、`嗯→恩` 的硬编码别名已实现。
6. **切句**：加入 word 后若为 `. ! ? , 。 ！ ？ ，` 则结束当前句（标点保留在句内）；
   末尾剩余非空成句。
7. **AddBlank**：`x=[0,t0,0,t1,…,0]`，tones 同样插 0；`L=2*n_phones+1`。
8. **模型参数**：`sid=1`、`noise_scale=0.667`、`noise_scale_w=0.8`、`length_scale=1/speed`
   （speed≠1）、`x_lengths=L`；每句独立推理后拼接。
9. **后处理**：`ScaleSilence(scale)`（默认 0.2）逐句执行；`std::isfinite` 检查；无重采样。

### 已知行为/取舍（与 N150 当前服务一致，非 bug）

- app.py 的规则顺序是 `date → number → phone → new_heteronym`。`number.fst` 先把数字
  转中文，因此 `phone.fst` 对常见手机号**几乎不触发**（`13800138000` 读成
  “一百三十八亿零一十三万八千”）；把 phone 放到 number 前（`WithRuleFSTs(...)` 或
  改默认顺序）才会得到“幺三八…”。这是当前服务的行为，包默认复刻它。
- `new_heteronym.fst` 插入 `#$|行长|$#`，但 sherpa 的 `MeloTtsLexicon` 不识别该标记
  （按 OOV 丢弃）；对 `副行长` 会把正确词条拆成 `副+行(xíng)+长`。包默认复刻该行为；
  如要修正，需要改前端/词典策略（当前未提供自动修正开关）。
- 无规则时 `3.5` 的 `.` 会被当标点切句；默认规则链用 `number.fst` 转成“三点五”避免。
- `Sentence.Text` 是**切词后保留的文本**（OOV 标记已省略），不是归一化全文；完整归一化
  文本用 `Frontend.NormalizeText`。
- `Synthesize` 在无 token 时返回 `ErrNoText`（sherpa 返回空音频/日志）；调用方应按
  无文本处理。
- `WithSynthLengthScale(<=0)` 即使 speed≠1 也会报 `ErrInvalidLengthScale`；sherpa 在
  speed≠1 时会忽略 length_scale。默认/合法参数下行为一致；如需严格复刻可只设 speed。
- 本模型是单说话人 zh_CN + English；`WithSpeakerID` 对 `n_speakers=1` 无效。没有
  BERT/jieba/多语言/多说话人接口。

### FST 实现与精确性

- 读取：OpenFST `vector`/`standard` 二进制（header 66B；每状态 final float32 + 弧数 int64；
  弧 16B：`ilabel,olabel,weight,nextstate`；0=epsilon；标签为 UTF-8 字节）。
- 归一化：对固定输入构造 `(rule_state, input_pos)` 乘积图（规则 epsilon 输入弧不消耗
  输入），按拓扑序松弛；等权路径由拓扑序决定（`(pos,state)` 最小堆），复刻
  `Compose + SingleShortestPath` 在 DAG 上的先到先得。若乘积图有环则退化为 Dijkstra
  （保证最短路；tie-break 可能与 OpenFST 不同，当前 MeloTTS 语料未触发）。
- 规则 FST 全量：1,314 状态 / 13,638 弧 / 234KB；`number.fst` 含非零权重（10–50）。
- 对照（全部纯 Go、无 cgo）：

| 测试 | 覆盖 | 结果 |
|---|---|---|
| `TestFSTNormalizationMatchesKaldifst` | 14 文本 × 默认 app 链 | 14/14 字节一致 |
| `TestFSTNormalizationRuleMatrix` | 14 文本 × 7 规则组合（none/date/number/phone/heteronym/all_app/phone_first） | **98/98 字节一致**（含 `13800138000`、`+8613800138000` 等并列路径） |
| `TestFrontendTokenizationMatchesSherpa` | 20 条单句真实 sherpa 向量 | 20/20 x/tones 精确一致 |
| `TestFrontendTokenizationMultiSentence` | 8 条多句（标点/英文逗号/冒号/引号/70 字长文） | 8/8 句数、L、x、tones 精确一致 |

参考数据位于 `testdata/`（`fst_ref.json`、`fst_rules_ref.json`、`frontend_ref.json`、
`frontend_multi_ref.json`），来自 kaldifst 1.9.2 与 sherpa-onnx 2.0.4 的真实运行；
生成与来源见 `/root/n150/work/tts-analysis.md` 与 `/root/n150/work/tts-model/vectors/`。

> 注：默认测试只覆盖文本前端（不加载 ONNX 模型），以避免 CI/低内存机器被 170MB
> 模型与 0.9GB 级运行时内存拖垮。模型端到端验证由 lead 在本机串行完成：
>
> - v00 `你好世界。`（L=19，45056 样本）：**优化前**纯 Go 47.4s（zero-noise 与 ORT
>   参考 `maxAbs=5.65e-6`、`meanAbs=9.22e-8`）；当前默认/SIMD 构建见下方性能表（本机最新
>   默认 3.73–3.99s / SIMD 450.0ms（完整日志；多次 436–483ms；TTS 第九阶段复测 455/487/450ms；**第十一阶段仅折叠 `tts-e2e` 438.6ms；第十二阶段 B 方案最新 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms**；默认构建 v00 3.638–3.735s、短句 1.098–1.107s、`a。` 1.198–1.249s；bit-identical，ORT maxAbs 3.69921e-6；**第十三阶段 B 扩展实测未保留（worker 池、K=11/7 全展开均未达保留阈值、已全部回滚；无新代码/新二进制；HEAD `a57ed14`）：当前 v00 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；B 方案已到上限（安全小优化预期 <1–2%）；N150 最新仍 `4eee82f6…`（无新预览）**））。
> - 极短文本 `。`（L=3，11264 样本）：**优化前** 11.7s；`a。`（L=5，13312 样本）
>   13.8s。极短文本会触发 MeloTTS 图中的 **Pad 负 padding（裁剪）**；`internal/ops`
>   已修复并补 `TestPadNegativePads` 回归。
> - 包内提供门控 smoke：`MELOTTS_E2E=1` 时 `TestSynthesizeShortTextSmoke` 会合成
>   `。` 并校验 11264 样本；测试 Skip 文案中的“约 12s”是优化前旧值，当前耗时见性能表
>   （约 0.9GB，默认 Skip）。

## 性能现状与风险（重要）

本包使用纯 Go `onnx` 解释器（无 cgo）；当前已完成 conv1d（im2col + GEMM）、
ConvTranspose1d（GEMM + col2im）、depthwise conv1d（直接内核）、**tap 融合 conv1d（TTS 第五阶段）**、
**1×1 conv 接入 tap 内核（TTS 第六阶段）**、**5x16 融合内核 / K=1 专用无内层循环内核 / K 循环 3-tap 展开（TTS 第七阶段）**、
**bias 融合进 24 个 tap/K1 内核 + 3 行尾内核 + K 循环按 3 展开（TTS 第八阶段）**、
**K=5 展开 + bias 广播 low/high 合并（TTS 第九阶段，部分落地）**、
**图优化 ConstantOfShape/Exp 常量折叠（第十一阶段；通用 ONNX）**、
**B 方案同类型 Cast/单输入 Concat 清理 + Pad 并行（第十二阶段；用户选 B，不做 INT8/汇编）**、
**B 扩展实验（第十三阶段，未保留、已全部回滚；无新代码/新二进制；B 已到上限）**、
4×16 AVX2+FMA GEMM 微内核、B panel packing 阈值 `M>=128`，以及 Add/Sub/Mul/Div 与
LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退，逐位一致）。
额外用 `GOEXPERIMENT=simd` 构建可启用编译器 SIMD。
本机 4 核实测（Go 1.26.8，`model_fixed.onnx` 固定噪声；ORT 1.32 为同机参考）：

| 用例 | 音频时长 | ORT 1.32 | 优化前 Go | 阶段一默认 / SIMD | 阶段二默认 / SIMD | 阶段五默认 / SIMD | 阶段六（tap）默认 / SIMD | 阶段七（5x16/K1）默认 / SIMD | 阶段八（bias/3 行尾）默认 / SIMD | 当前默认 | 当前 `GOEXPERIMENT=simd`（完整 / 多次） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v00（`你好世界。`，L=19，T=88） | 1.02s | 0.106s | 47.4s | 5.29s / 2.44s | 3.81s / 0.977s | 3.745s / 0.750s | 3.82–4.00s / 541ms / 560ms | 3.53–3.76s / 564–584ms（min 564，中位约 576） | 3.80–3.99s / 515ms | **3.73–3.99s** | **450.0ms（完整；多次 436–483ms）** |
| 短文本 `。`（L=3，T=22，11264 样本） | 0.255s | — | 11.7s | 1.50s / 0.70s | 1.14s / 0.346s | 1.158s / 0.273s | 1.01–1.15s / 200ms / 217ms | —（默认未单列）/ 186.5–196.4ms | 1.039–1.124s / 176.6ms | **1.068–1.070s** | **157.8ms（完整；多次 149–166ms）** |
| 短文本 `a。`（L=5，13312 样本） | — | — | 13.8s | 1.61s / 0.79s | 1.24s / 0.346s | 1.272s / 0.279s | 1.09–1.37s / 202–205ms | 1.227–1.247s / 187.3–215.2ms | 1.171–1.357s / 184.4ms | **1.214–1.252s** | **168.7ms** |
| v14（`嗯呣。`，L=11，T=58） | 0.67s | 0.070s | 31.0s（连续两次 31.02/31.04s） | 未复测 | 未复测 | 未复测 | 未复测 | 未复测 | 未复测 | 未复测 | 未复测 |

- 相对最初：v00 SIMD 47.3s → **0.450s 约 105×**（约 1.022s 音频）；短句 SIMD 11.7s → **0.158s 约 74×**。
  相对阶段八：v00 515ms → 450.0ms（完整，约 **−12.6%**；多次 436–483ms）；短句 176.6ms → 157.8ms
  （完整，约 **−10.6%**；多次 149–166ms）；`a。` 184.4ms → 168.7ms（约 **−8.5%**）。当前默认 v00 约为当前
  SIMD 的 **8.3–8.9×**、短句约 **6.8×**、`a。` 约 **7.2–7.4×**。优化前/阶段一/阶段二/阶段五/阶段六/阶段七/阶段八数值保留为阶段记录；**表内“当前默认/当前 GOEXPERIMENT=simd”为 TTS 第八阶段（图优化前）完整实测；图优化/ B 方案最新见上方第十一/十二阶段 bullet（B 方案 v00 完整 417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s）；第十三阶段 B 扩展实测基线 v00 385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s（无代码变更；B 已到上限）。旧 profile 第八阶段仅作历史。**
- 数值精度（与 ORT 参考的 `maxAbs`）：v00 默认构建约 **8.77e-6**、当前 SIMD 约 **3.69921e-6**（bias 融合后逐位不变）；
  `。` 当前约 **7.74e-8**；`a。` 当前约 **7.31e-8**（优化前 v00 zero-noise 为 5.65e-6，同一量级）。
- 内存峰值约 **0.86–0.9GB**（优化前 v14 单实例 857MB；bridge 进程内 TTS 烟测 `"。"` 整进程
  VmHWM 880MB，含 bridge 自身）；N150 最新（第十二阶段）预览整进程峰值（含双后端）为 TTS v00 后
  约 1.971GB、流式后约 2.405GB、13.6s 后约 3.083GB、42s 后约 3.366GB，无 OOM（阶段十一为
  1.983/2.390/3.120/3.406GB；阶段十为 1.998/2.380/3.118/3.404GB）。加载约 0.15–0.8s（视缓存/进程）。
- 已完成的优化：
  - **bias 融合 + 3 行尾 + K 循环展开（TTS 第八阶段，已落地）**：bias 融合进 24 个 tap/K1 内核
    （签名加 bias；累加器从 0 开始、store 前在寄存器内加 bias；去掉独立 `addBiasF32SIMDParallel` 与
    scratch clear；maxAbs 逐位不变）；新增 **3 行尾内核 3x16/3x8/3x4**；2x16/1x16 与 8 列尾内核的
    K 循环按 3 展开（3x16 含 K=3 特化）。**本轮未做 Pad/binary/小 OC ConvTranspose 并行**（单点 <2%、
    wall <1–2%，范围外，停止）；**`GOAMD64=v3` 本机无稳定收益、不改默认构建**。
  - **K=5 展开 + bias 广播 low/high 合并（TTS 第九阶段，部分落地）**：`gemm` 增加 **K=5 展开**
    （含 2x16/1x16 等既有路径）、**bias 广播 low/high 合并**；保留的 gemm 改动默认启用，
    maxAbs 仍 v00 3.69921e-6 / `。` 7.74e-8 / `a。` 7.31e-8；本机最新测 `/tmp/tts-v00-s9k5`
    **455ms**、`-s9bm` **487ms**、`-s9pad` **450ms**（host 波动；上阶段 450–483ms），**无明确可复现
    提升**；N150 最新 v00 **1.411s**（上一版 1.444s，约 −2.3%，含轮次噪声）；**K5 展开/广播合并
    在本机与 N150 仅 0–2% 级，未显著改变 RTF**。**Pad 并行实验曾因 subagent 失败未验证/未合入（第九阶段历史状态）；
    该能力已在第十二阶段 B 方案验证并落地（`padDenseWithMode` 并行、`pad_parallel_test.go`，见上）。**
    `GOAMD64=v3`、窄尾、4 行、并行阈值 A/B 均无净收益（见下）。
  - **图优化 ConstantOfShape + Exp 常量折叠（第十一阶段，已落地；通用 ONNX、不按模型名）**：
    `internal/optimize/general.go` 将 `ConstantOfShape`、`Exp` 加入 `foldableOps`，`fold_constants`
    可折叠常量形状掩码（TTS 图约 **216 个 ConstantOfShape + 1 个 Exp**）；新增
    `TestFoldConstantsConstantOfShapeAndExp`（`internal/optimize/passes_test.go`）。**仅 folding 时**本机
    `tts-e2e` 零噪声 v00 **438.6ms**（优化前约 450–487ms）、harness 406/416/425ms、短句 `。` **147.8ms**
    （优化前 157.8ms）；与优化前 Go 输出 **bit-identical**（maxAbs old-vs-new=**0**）、与 ORT maxAbs 仍
    **3.69921e-6**。**第十二阶段 B 方案已落地**：新增 `internal/optimize/noop_cast.go`（`eliminateNoopCast`，
    pipeline 在 `fold_constants` 后新增 `eliminate_noop_cast`）保守静态类型推断，仅删除源/目标类型相同且
    非图输出的 Cast、单输入 Concat；异类型、类型未知、图输出保留；测试 `internal/optimize/noop_cast_test.go`；
    TTS 静态扫描约 **303 个同类型 Cast、1 个单输入 Concat**，**实际删除数量未单独统计（不要写“删了 303 个”
    为实测）**。Pad 并行：`internal/ops/slice_pad_tile.go` 的 `padDenseWithMode` 改为 `forEachRangeParallel`
    按输出区间并行，`padParallelMin=2048`，`activeActConfig.ParallelOpsWorkers()` 优先否则 `GOMAXPROCS`，
    `UseParallelOps=false` 串行；constant/reflect/edge、负 pads、constant 非零预填充均覆盖；测试
    `internal/ops/pad_parallel_test.go`（并行 vs 串行逐位一致、关并行回退；定向 `-race` 通过）；TTS 154 个
    Pad v00 串行 **18.22ms** → 并行 **9.68ms**；TTS ABBA v00 中位 **411.6→400.3ms**（约 **−2.7%**），短句持平。
    **B 方案本轮最后本机**：v00 完整 **417.6ms**（采样 400/410/431；`tts-e2e` 424.5ms；harness 366–413ms）、
    短句 `。` **137.0ms**（采样 128.6–137.2）、`a。` **163.7ms**；默认构建 v00 **3.638–3.735s**、短句
    **1.098–1.107s**、`a。` **1.198–1.249s**；maxAbs v00 **3.69921e-6** / 短句 **7.74162e-8** / `a。`
    **7.31088e-8**，默认 maxAbs **8.769e-6 / 7.497e-8 / 6.729e-8**；与优化前 Go **bit-identical**、与 ORT
    maxAbs 仍 **3.69921e-6**。**N150 v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写
    已实时）**，短句 0.424s、流式 1.446s；**本机收益与 N150 不同步，不要写 N150 因 B 方案显著变快**。
    **第十三阶段（B 扩展实测，未保留；无新代码/新二进制；HEAD `a57ed14`）**：worker 池（临时实现）未达保留
    阈值（v00 ABBA 中位 384.9→392.2ms，慢约 1.9%；短句中位 142.2→136.1ms 含 201.9ms 离群；完整日志
    403.16→419.31ms 未更快）与 K=11/7 完全展开（微基准 0.5–2.5%，整体 v00 预计 <1%，icache 压力）均未采用、
    已全部回滚。当前 v00 本机 **385–405ms**（完整日志 403.16ms）、短句 **138.81ms**、`a。` **156.41ms**、默认
    v00 **3.842s**；maxAbs 不变 **3.69921e-6 / 7.74162e-8 / 7.31088e-8**。当前 profile（B 扩展实测）：
    wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；
    `conv1dTap5x16F32` 60.78%/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、
    Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；旧 profile（TTS 第八阶段）
    保留为历史。**B 方案已到上限**：剩余 5x16 72.6% cum、Load 7.8%、Store/memmove 各 3.9%、scheduler 3–5%、
    Pad 闭包 2.9%；约束下继续安全小优化预期 **<1–2%**；**不做 INT8/量化、不写汇编（用户选 B）**；再明显提速
    只能 A（INT8+VNNI/汇编，质量风险）或 C++/ORT。已排除/无收益：worker 池、K=11/7 全展开、非 same-shape
    binary（2.6ms/0.6%）、bias 广播（已做）、Pad 并行（已提交约 2%）、5x16/4 行/窄尾/阈值/GOAMD64、K=5（已做）、
    PGO、SDP 裁剪。**最新 N150 仍 `4eee82f6…`（无新预览/无新二进制）；TTS no-go、ASR 当前 no-go 维持；生产仍 Python，未切。**
  - **5x16 融合内核 / K=1 专用内核 / K 循环 3-tap 展开（TTS 第七阶段，已落地）**：
    - **5x16 融合内核**（含 5x8/5x4）：10 YMM 累加器 + 2B + 1A = **13 个寄存器**；`conv1dTapGroupSize`
      自适应行分组，默认 **5 行**（`conv1dTap5RowsEnabled` 默认 true）；当 5 行组不足以填满 worker 时
      回退 4 行组。
    - **K=1 专用无内层循环内核**：`conv1dK1Tap5x16/4x16/2x16/1x16` 等（`conv1dK1FastKernelEnabled`
      默认 true）；无 `for k`、无 im2col/B panel/权重打包。
    - **K 循环按 3 tap 展开**：K=3 原本已展开；K=5/7/11 通用分支每次展开 3 tap，保持 (ic,k) 顺序。
    - **本轮未新增并行代码**：`addBias` 已按行并行、ConvTranspose col2im 已按 ocPerGroup 并行、
      binary same-shape 已并行；低 OC 列拆分收益小未做；Pad/非 same-shape binary/小 OC ConvTranspose
      仍串行。
    - N150 可 A/B 候选开关：`conv1dTap5RowsEnabled=true`、`conv1dK1FastKernelEnabled=true`、
      `conv1dTapNarrowTailsEnabled=false`、`conv1dParallelMinWork=500000`。
  - **1×1 conv 接入 tap（TTS 第六阶段，已落地）**：对 `K=1`、`stride=1`、`pad=0`、`outL==L`、`group=1`
    的 float32 conv1d，SIMD+tiled 下走 `conv1dF32K1TapGemm`（内部 `conv1dK1TapEnabled` 默认 true）：
    直接使用输入 `[C,L]`，**无 im2col、无 B panel、无权重打包**；`L%8!=0` 时仅在 scratch 中把每行
    补零到 8 的倍数再裁回。行尾统一 2x16/2x8/2x4、1x16/1x8/1x4（4/2/1 行）；4 列 128-bit 尾由
    `conv1dTapNarrowTailsEnabled` 控制，**默认 false**（本机略慢约 4%；N150 可在构建前临时置 true
    做 A/B）。并行阈值改为包内变量 `conv1dParallelMinWork = 500000`。**6x16 试验本机慢约 9%，已移除；
    2x32 / 4x32 试验未采用。**
  - **tap 融合 conv1d（TTS 第五阶段，已落地）**：对 float32、stride=1、group=1 dense Conv1d，
    不再 im2col、不复制 B panel；对输入做一次零 padding 后，用融合 tap 微内核（4x16/4x8/4x4、
    5x16/5x8/5x4、3x16/3x8/3x4、2x16/2x8/2x4、1x16/1x8/1x4）按 (ic,k) 累加；权重保持原
    `[OC][C][K]` 直接读取（无重排/持久缓存）；每个 C 输出块只 load/store 一次；K=3 展开；
    `outL` 向上补到 8 的倍数（窄尾时 4 的倍数）写 worker 私有 scratch 再裁回；按 4/5 行组并行；
    门控 `kc.SIMDEnabled() && kc.TiledGEMMEnabled()`（内部 `conv1dFusedTapEnabled` 默认 true），
    其余走旧 col+GEMM 回退；**无新增公开 KernelConfig 字段**；输入 scratch 复用、TTS 最大额外几 MB。
    旧的 im2col 直写 packed B 实验已移除（收益不稳定）；strided tap 路径也已移除（短句更慢）。
  - conv1d：im2col + 现有 GEMM（默认构建/非 tap 回退；K=1 特化、scratch 复用、按输出通道并行）；
  - ConvTranspose1d：GEMM + col2im（支持 stride / dilation / 正负 pad / `output_padding` /
    `output_shape` / group / bias；`UseConvTransposeGEMM` 门控，关闭回退原标量散射）；
  - depthwise conv1d：直接内核（`UseDepthwiseKernel` 门控，失败/关闭回退 im2col + GEMM）；
  - 4×16 AVX2+FMA GEMM 微内核、B panel packing 阈值 `M>=128`、Add/Sub/Mul/Div 与
    LeakyRelu/Relu/FusedConv epilogue 真 SIMD 化（`UseSIMD=false` / 非 SIMD 回退逐位一致）；
  - `GOEXPERIMENT=simd` 进一步向量化上述热点。
- **剩余热点（最近一次 profile 为 TTS 第八阶段；本轮未重跑）**：`conv1dTap5x16F32` **61.47% flat / 72.48% cum**、
  BroadcastFloat32x8 **10.09%**（含 A/bias 广播）、Pad **3.67%**、StoreSlice **3.67%**（从 14.4% 降下）、
  microKernel4x16 **1.83%**、binaryOp.func4 **0.92–1.83%**、3x16/4x16 各 **0.92%**、Load **1.83%**、
  ConvTranspose+col2im **~1.8%**、runtime/GC 其余；平均 **2.05–2.61 核**（宿主受干扰；N150 2.74）。
  剩余上限：5x16 cum **72.5%**、Broadcast ~**10%**（bias 广播可合并每行一次，<1%）、行尾 **5–7%**、
  Pad/binary 串行 **3–5%**（旧 profile 时点；Pad 已并行化，本轮未重跑；wall <1–2%）；**450ms 接近 5x16 FMA+store+必要 load/broadcast 下限**；
  TTS 第九阶段 K=5 展开/bias 广播合并仅 0–2% 级，未显著改变 RTF；**B 方案（第十二阶段）**本机 v00 完整 417.6ms（采样 400/410/431；`tts-e2e` 424.5ms、仅 folding 438.6ms、harness 366–413ms；优化前约 450–487ms）、短句 137.0ms、`a。` 163.7ms；默认构建 v00 3.638–3.735s；bit-identical、ORT maxAbs 3.69921e-6；**N150 v00 1.317s（上一版 1.432s，约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写已实时）、短句 0.424s、流式 1.446s；本机收益与 N150 不同步，不要写 N150 因 B 方案显著变快**。**当前 profile（B 扩展实测）**：wall 428.96ms、CPU 1.02s、平均约 2.38 核（宿主有其他负载；安静时 2.57–2.7，N150 2.74）；`conv1dTap5x16F32` 60.78%/72.55% cum、Load 7.84%、memmove/Store 3.92%、microKernel4x16 2.94%、Pad 闭包 2.94%、futex 1.96%、schedule/goexit0 2.94%、scheduler/goroutine 约 3–5%；旧 profile（TTS 第八阶段）保留为历史。**B 方案已到上限（第十三阶段 B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制；当前 v00 385–405ms/完整 403.16ms、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；约束下安全小优化预期 <1–2%；不做 INT8/量化、不写汇编，用户选 B；再明显提速只能 A 或 C++/ORT）**；剩余仅非 same-shape binary（实测 <1% 未改）、共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制，6x16 更慢已停）；**Pad 并行已落地**（154 Pads 18.22→9.68ms；ABBA 411.6→400.3ms，约 −2.7%，短句持平），不再写未合入；下一步可试 N150 组合 A/B；
  `GOAMD64=v3`/窄尾/4 行/并行阈值 A/B 均无净收益，
  当前默认仍最好/并列最好，不改默认/不为 N150 特化；更大提升需算法级或 int8/专用内核。另可考虑裁剪 `sdp` 分支（×0，约 2.4k/10.7k 节点，**未合入**）、
  合并/特化小算子、减少临时分配；不要删除 prior 的 `RandomNormalLike`（生产需要随机性）。
  **注意：N150 v00 仍约 1.4x 实时（RTF≈1.40），不要写已实时；图优化本机收益不同步到 N150 v00。**
- **N150 最新预览（第十二阶段，新 SIMD 二进制，SHA `4eee82f6…5defed`，`GOMEMLIMIT=3GiB GOMAXPROCS=4`）**：
  TTS `。` **0.424s**、v00 **1.317s**（1.022s 音频，**RTF≈1.29，仍约 1.3x 实时，不要写已实时**；上一版 1.432s，
  约 **−8%**）、流式输入 **1.446s**；ASR 2s **0.903s**（0.452）、13.6s **5.823s**（0.428）、42s **19.298s**（0.459），
  文本全匹配、FAILURES 0；峰值 RSS（含双后端）TTS v00 后 1.971GB、流式后 2.405GB、13.6s 后 3.083GB、
  42s 后 3.366GB，无 OOM；预览已停止、11300/17860 关闭；生产 10300/7860、三服务、settings SHA 未变；
  **未切生产**。同轮默认二进制 `f024f404…12152f` 未单独 N150 实测。**B 方案本机收益（完整 417.6ms /
  `tts-e2e` 424.5ms）与 N150 不同步；N150 v00 1.317s 较上一版 1.432s 约 −8%，但不要写“N150 因 B 方案显著变快”。**
  **第十三阶段 B 扩展失败实验已全部回滚，无新代码/新二进制、无新 N150 预览；最新 N150 仍 `4eee82f6…`
  （v00 1.317s、短句 0.424s、流式 1.446s、ASR 0.903/5.823/19.298s）；B 方案已到上限（安全小优化预期
  <1–2%）；TTS no-go / ASR 当前 no-go 维持；用户选 B（安全小优化、不做 INT8/汇编）；生产仍 Python、未切。**
- **N150 TTS 构建变体 A/B/C/D/E（tts-analysis，干净 `3d98c26` 副本；变体测试时当前默认 `1ef1d24b…`；非最新 `4eee82f6…`；已清理）**：
  当前默认（`conv1dTapNarrowTailsEnabled=false`、`conv1dTap5RowsEnabled=true`、`conv1dParallelMinWork=500000`、
  `GOAMD64=v1`）**仍是最好的/并列最好**；相对干净 base：**A 窄尾 v00 +0.8%**、**B 4 行 +6.3%**、
  **C 并行阈值 200k +0.2%**、**D `GOAMD64=v3` +2.2%**、**E A+C +1.3%**；相对当前默认 A/C/E v00 慢
  0.5–1.6%、短句差 −0.6%~+0.8%（噪声级）；**B 明确慢 6.3%**、**D 无稳定收益**；**不改默认/不为 N150 特化**。
  热态：当前默认 `。` 0.4880/0.4668s、v00 1.5269/1.4924s（同轮 lead 0.461/1.444）；干净 base
  `。` 0.4991/0.4684s、v00 1.5316/1.4977s；TTS-only 峰值 1.69–2.11GB、最低 avail 4669–5074MB、无 OOM；
  完整记录见 `/root/n150/work/n150-tts-variants-phase9.md`（未入库，描述性引用）；**最新 `4eee82f6…` 未重复变体测试（上一版 `f6fe39b4…`、`02f2df2c…` 亦未重复）**。
- **与现网 Python 对比（同一模型，已核实）**：N150 Python `melo-tts-api/app.py` 的
  `MODEL_DIR=/opt/light-tts/models/vits-melo-tts-zh_en`，加载同一 `model.onnx`（sha256
  `bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d`，与 Go 本地 `tts-model` 相同）；
  Python 用 **sherpa-onnx C++/ORT**（`MELO_THREADS=4`），Go 用纯 Go ONNX 运行时 + Go FST/lexicon
  前端。**不是不同模型**，性能差来自运行时/前端实现。N150 Python 实测（只读请求）：TTS `。` **0.179s**、
  v00 **0.696s**（RTF≈0.68，实时）；Go 最新 0.424/1.317s（仍慢于 Python）。**当前 Python 生产版 TTS
  比纯 Go 快；TTS 为 no-go（保留现网 Python，等 RTF≈1.0 以内再评估）；不整体切双 go。**
- **ASR QA/五语种回归（详见 [stt/sensevoice/QA.md](../../stt/sensevoice/QA.md)；回归记录 `n150-asr-regression.md` 未入库）**：N150 生产
  `/opt/tts/bin/python` 的 sherpa-onnx 2.0.4（C++/ORT，4 线程）用同一 `model.int8.onnx` + tokens：
  `zh_2s.wav` → **`开饭时间`**、13.6s → 标准 66 rune，与 Go 一致；Go fp32 对 2s 也 `开饭时间`。
  **`开放时间` vs `开饭时间` 是 FunASR PyTorch vs sherpa-onnx ONNX 管线差异，不是 Go 前端/int8 bug**。
  N150 五语种回归（更早 `511a91c9…`；非最新 `4eee82f6…`）7 个 WAV **3/7 相同、4/7 不同**
  （`en gold→code`、`ja/ko/zh_2s` 差异；Go 稳态慢 FunASR 3.7–4.4×；仅 7 条样本，不是 CER/WER）；
  **ASR 当前建议 no-go 切生产**（仅强需求去 Python/PyTorch 依赖时以 `http TTS + go ASR` 非关键小流量灰度、
  保留 FunASR 回滚）。sherpa C++ 仍明显快于 Go（此前约 **6–6.6×**；2s 0.144–0.154s vs Go 本轮 0.903s/此前 0.934–0.979s；13.6s
  0.889–0.970s vs Go 本轮 5.823s/此前 6.104–6.308s；倍率随轮次/热态波动）；纯 Go 约束下 matmul 内核已接近上限，**不再重构 matmul 内核**。
- N150 上 ORT 的 70 字基线（4 线程）为 RTF **0.759**（9.05s / 11.91s）；纯 Go 当前 SIMD v00
  RTF≈1.29，**仍不能替代 ORT/现网实时服务**（较长文本/多句会线性累加；SIMD 构建还取决于目标 CPU/
  工具链）。
- 当前适合：离线/句级流式、低并发、正确性验证与后续优化基线；**不要**对 Web/Wyoming 承诺
  实时 RTF。N150 最新预览已完成，TTS 仍是切生产的主要门槛、**TTS no-go**；ASR 当前建议 no-go 切生产
  （仅强依赖需求时灰度）；B 方案已落地：ConstantOfShape/Exp 折叠 + 同类型 Cast/单输入 Concat 清理 + Pad 并行（本机 v00 完整
  417.6ms / `tts-e2e` 424.5ms / harness 366–413ms、短句 137.0ms、`a。` 163.7ms；bit-identical，ORT maxAbs
  3.69921e-6）；N150 v00 1.317s（较上一版约 −8%；RTF≈1.29，仍约 1.3x 实时，不要写已实时）；**第十三阶段
  B 扩展 worker 池/K=11/7 全展开未达保留阈值、已全部回滚；无新代码/新二进制、无新 N150 预览；当前 v00
  385–405ms（完整 403.16ms）、短句 138.81ms、`a。` 156.41ms、默认 v00 3.842s；B 方案已到上限（约束下安全
  小优化预期 <1–2%）；不做 INT8/量化、不写汇编（用户选 B）；再明显提速只能 A（INT8+VNNI/汇编，质量风险）
  或 C++/ORT**；剩余仅非 same-shape binary（2.6ms/0.6% 未改）、
  共享 bias 广播已做（`289a271`；剩余 A 广播受寄存器限制，6x16 更慢已停）；K=5 展开/bias 广播合并仅 0–2% 级；
  N150 变体 A/B 当前默认最优，不改默认/不为 N150 特化；更大提升需算法级或 int8/专用内核。

## 测试

包内测试在缺少模型目录时自动 `t.Skip`；仅前端测试时可指向任意含
`lexicon.txt`/`tokens.txt`/4 个 FST 的目录：

```bash
cd /root/n150/onnx-purego-interpreter
MELOTTS_MODEL_DIR=/root/n150/work/tts-model \
  go test ./tts/melotts -run 'TestFSTNormalization|TestFrontendTokenization' -v
```

预期：4 个测试全部 PASS（约 0.4s，前端内存很小）。

全量 `go test ./...` 会运行仓库其它包（当前工作树含并发 WIP）；`tts/melotts` 的测试
可直接用上面的命令单独跑。模型端到端（纯 Go 推理）耗时长、内存大，默认只跳过；需要时
在内存充足时**串行**运行短文本 smoke：

```bash
MELOTTS_MODEL_DIR=/root/n150/work/tts-model MELOTTS_E2E=1 \
  go test ./tts/melotts -run TestSynthesizeShortTextSmoke -v
```

更长的 v00 对照可使用 `/root/n150/work/tts-model/vectors/` 的固定噪声向量与
`gotest/` 参考实现；不要在 N150 或 8GB 内存机器上并发运行多个模型实例。

## 文件

- `frontend.go`：`Frontend`、NFC、规则 FST 链、标点/切词/PhraseMatcher、lexicon、切句、AddBlank。
- `fst.go`：OpenFST binary 读取、乘积图最短路、tie-break。
- `audio.go`：`scaleSilence`（C++ `ScaleSilence` 的 Go 实现）。
- `synth.go`：`New`、`Synthesize`、`SynthesizeStream`、模型输入构造与输出校验。
- `options.go`：构造/单次合成选项与 N150 默认参数。
- `frontend_test.go`、`frontend_extra_test.go`：前端与 FST 回归（见上）。
- `testdata/`：kaldifst/sherpa 参考向量（不依赖 Python 运行）。
