# 算子覆盖

本表共收录 **198** 个算子：纯 Go 已支持 **165** 个（约 83.3%；其中 `MatMulInteger` 为部分支持），未支持 **13** 个，暂不计划支持 **20** 个（合计未支持 33 个）。统计按本表逐行计数（截至 2026/12/24，包含本 fork 新增的 6 个随机算子与 `MatMulInteger`）。<br>
本文档为中文版；算子名称与代码标识保持英文。

## 图例

| 符号 | 含义 |
|---|---|
| ✅ | 已支持 |
| ❌ | 未支持 |
| **Go** | 实现状态 |
| **Test** | Python ORT 对比测试（`generate_test_models.py`）的状态 |
| **Types** | 支持的数据类型 |

**类型缩写：** f32=float32, f64=float64, i32=int32, i64=int64, u8=uint8, i8=int8, bool=uint8 boolean

**未支持算子清单（共 33 个）：**

- **未支持（13 个）**：GlobalLpPool、LpPool、MaxUnpool、CenterCropPad、Col2Im、Scatter、TensorScatter、ConvInteger、AffineGrid、ImageDecoder、BlackmanWindow、HammingWindow、HannWindow。
- **暂不计划支持（20 个）**：见文末“暂不计划支持”表。

> **关于 Test 列：** ✅ 表示存在 Python ORT 对比测试（`generate_test_models.py`），当前共 124 个。本次新增的 6 个随机算子与 `MatMulInteger` 暂未加入 ORT 逐元素对比：随机数实现不要求与 ORT 逐位一致，`MatMulInteger` 当前由 Go 单元测试覆盖；因此它们的 Test 列留空。

> **opset / domain 说明：** Session 加载期执行严格 opset/domain 校验（`analysis.ValidateModelOpsets` + `analysis.DefaultOpsetPolicy`，实现见 `internal/analysis/opset.go` 及测试）：不支持的算子/域、缺失或冲突的 opset、明显的版本语义矛盾会在加载期报错；未覆盖的 opset 18 语义保留为 warning。默认不限制最大 opset（**不拒绝 >18 的模型**）；MeloTTS 加载 warnings=0。`ai.onnx` 域归一为默认域；`com.microsoft` 域的 `Attention` / `RotaryEmbedding` 已支持，同时保留默认域别名。

---

## 算术运算

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Abs | ✅ | ✅ | f32 f64 i32 i64 | |
| Add | ✅ | ✅ | f32 f64 i32 i64 | 支持广播 |
| Ceil | ✅ | ✅ | f32 | |
| Div | ✅ | ✅ | f32 f64 i32 i64 | 支持广播 |
| Einsum | ✅ | ✅ | f32 | 1 输入（转置）/ 2 输入（收缩） |
| Floor | ✅ | ✅ | f32 f64 i32 i64 | |
| Max | ✅ | ✅ | f32 | |
| Mean | ✅ | ✅ | f32 | |
| Min | ✅ | ✅ | f32 | |
| Mod | ✅ | ✅ | f32 f64 i32 i64 | fmod 属性 |
| Mul | ✅ | ✅ | f32 f64 i32 i64 | 支持广播 |
| Neg | ✅ | ✅ | f32 f64 i32 i64 | |
| Pow | ✅ | ✅ | f32 f64 i32 i64 | 支持广播 |
| Reciprocal | ✅ | ✅ | f32 f64 i32 i64 | |
| Round | ✅ | ✅ | f32 | 银行家舍入 |
| Sign | ✅ | ✅ | f32 | |
| Sqrt | ✅ | ✅ | f32 f64 i32 i64 | |
| Sub | ✅ | ✅ | f32 f64 i32 i64 | 支持广播 |
| Sum | ✅ | ✅ | f32 | |
| BitShift | ✅ | | u8 | LEFT / RIGHT（仍仅 uint8） |
| BitwiseAnd | ✅ | | i8 i16 i32 i64 u8 u16 u32 u64 | 全部 8 个整型（第六批扩展）；浮点类型与操作数类型不匹配明确报错；**第九批**：多向广播（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 整型全测；`BitwiseNot` 逐元素）；测试 `bitwise_broadcast_test.go` |
| BitwiseNot | ✅ | | i8 i16 i32 i64 u8 u16 u32 u64 | 全部 8 个整型（第六批扩展）；浮点类型明确报错 |
| BitwiseOr | ✅ | | i8 i16 i32 i64 u8 u16 u32 u64 | 全部 8 个整型（第六批扩展）；浮点类型与操作数类型不匹配明确报错；**第九批**：多向广播（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 整型全测；`BitwiseNot` 逐元素）；测试 `bitwise_broadcast_test.go` |
| BitwiseXor | ✅ | | i8 i16 i32 i64 u8 u16 u32 u64 | 全部 8 个整型（第六批扩展）；浮点类型与操作数类型不匹配明确报错；**第九批**：多向广播（标量/1D/尾部补维/非对称；不兼容 shape 报错；8 整型全测；`BitwiseNot` 逐元素）；测试 `bitwise_broadcast_test.go` |
| Det | ✅ | | f32 | LU 分解，支持批处理 |
| EyeLike | ✅ | | f32 | k（对角线偏移） |

## 线性代数

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Gemm | ✅ | ✅ | f32 f64 i32 i64 | transA / transB / alpha / beta |
| MatMul | ✅ | ✅ | f32 f64 i32 i64 | 支持 N 维批量、float32 专用 GEMM |
| Trilu | ✅ | ✅ | f32 f64 i32 i64 | upper / lower |

## 激活函数

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Clip | ✅ | ✅ | f32 | min / max 输入（ReLU6 等） |
| Elu | ✅ | ✅ | f32 f64 | |
| Gelu | ✅ | ✅ | f32 | opset 20 |
| HardSigmoid | ✅ | ✅ | f32 f64 | |
| HardSwish | ✅ | ✅ | f32 f64 | |
| LeakyRelu | ✅ | ✅ | f32 f64 | alpha 属性 |
| LogSoftmax | ✅ | ✅ | f32 | |
| Mish | ✅ | ✅ | f32 | opset 18 |
| PRelu | ✅ | ✅ | f32 | 逐通道 slope |
| Relu | ✅ | ✅ | f32 f64 | |
| Selu | ✅ | ✅ | f32 | |
| Sigmoid | ✅ | ✅ | f32 f64 | |
| Softmax | ✅ | ✅ | f32 f64 | opset < 13 / >= 13 |
| Softplus | ✅ | ✅ | f32 | |
| Softsign | ✅ | ✅ | f32 | |
| Tanh | ✅ | ✅ | f32 f64 | |
| Celu | ✅ | | f32 | alpha |
| Hardmax | ✅ | | f32 | axis |
| Shrink | ✅ | | f32 | bias / lambd |
| Swish | ✅ | | f32 f64 | SiLU（x·sigmoid(x)） |
| ThresholdedRelu | ✅ | | f32 | alpha 阈值 |

## 三角 / 超越函数

> **注：** Cos、Sin、Exp、Log、Erf、Sqrt 等算子的 i32/i64 支持是 ONNX 规范之外的 Go 实现扩展。这些值会在内部转换为 float64 计算，再舍入回原整数类型返回。

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Acos | ✅ | ✅ | f32 | |
| Asin | ✅ | ✅ | f32 | |
| Atan | ✅ | ✅ | f32 | |
| Cos | ✅ | ✅ | f32 f64 i32 i64 | |
| Cosh | ✅ | ✅ | f32 | |
| Erf | ✅ | ✅ | f32 f64 i32 i64 | 用于 GELU 计算 |
| Exp | ✅ | ✅ | f32 f64 i32 i64 | |
| Log | ✅ | ✅ | f32 f64 i32 i64 | |
| Sin | ✅ | ✅ | f32 f64 i32 i64 | |
| Sinh | ✅ | ✅ | f32 | |
| Tan | ✅ | ✅ | f32 | |
| Acosh | ✅ | | f32 | |
| Asinh | ✅ | | f32 | |
| Atanh | ✅ | | f32 | |

## 卷积 / 池化

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| AveragePool | ✅ | ✅ | f32 f64 | count_include_pad |
| Conv | ✅ | ✅ | f32 f64 | im2col+GEMM，depthwise 特化，auto_pad；3-D conv1d float32 走 im2col+GEMM（默认约 9x），depthwise conv1d 直接内核（`UseDepthwiseKernel` 门控，失败/关闭回退 im2col+GEMM） |
| ConvTranspose | ✅ | ✅ | f32 f64 | 支持 1-D（3-D 输入与权重，如 VITS 上采样）与 2-D（4-D 输入）；1-D 的 float32 路径使用 GEMM + col2im（支持 stride / dilation / 正负 pad / `output_padding` / `output_shape` / group / bias；`UseConvTransposeGEMM` 门控，关闭回退标量散射）；**第八批**：`auto_pad`（NOTSET/SAME_UPPER/SAME_LOWER/VALID）与 `output_shape` 校验/实现（`convtranspose_validate.go`；与 pads 冲突报错、VALID+output_shape 报错、SAME 公式含 output_padding/output_shape、output_shape 反推 pads 并忽略显式 pads、不可达/长度/非正报错；analysis conflict）；**已知剩余**：普通显式 pads 的 2D `output_padding` `[h,w]` 解释问题未改（未改性能路径）；测试 `convtranspose_validate_test.go`；1-D 由 Go 单测覆盖（含快速路径），现有 ORT 对比用例为 2-D |
| GlobalAveragePool | ✅ | ✅ | f32 f64 | |
| GlobalMaxPool | ✅ | ✅ | f32 | |
| MaxPool | ✅ | ✅ | f32 f64 | 2×2s2 / 3×3s2 快速路径 |
| Upsample | ✅ | ✅ | f32 | opset ≤ 9，nearest 模式；与 Resize 共享路径改 asymmetric+floor（scale=2 不变、小数 scale 更正确）；测试 `resize_nearest_test.go` |
| GlobalLpPool | ❌ | | | |
| LpPool | ❌ | | | |
| MaxUnpool | ❌ | | | |

## 归一化

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| BatchNormalization | ✅ | ✅ | f32 f64 | 推理模式，支持 Conv+BN 融合 |
| Dropout | ✅ | ✅ | f32 f64 i32 i64 u8 | 推理时直通 |
| GroupNormalization | ✅ | ✅ | f32 | num_groups / num_channels 缩放；**第八批**：校验与语义修正（`groupnorm_validate.go`、`norm_extra.go`；X/scale/bias f32、三输入、num_groups>0 且整除 C、scale/bias 形状一致；v18–20 `[num_groups]`、v21+ `[C]`、未知版本兼容；`stash_type` v<21 携带报错、v21+ 仅 1；**修正 `[num_groups]` 按组展开到 `[C]` 后再算，非均匀 scale/bias 对齐 ORT**；测试 `groupnorm_validate_test.go`） |
| InstanceNormalization | ✅ | ✅ | f32 f64 | |
| LayerNormalization | ✅ | ✅ | f32 f64 | opset 17；支持多输出 `Mean` / `InvStdDev`；f64 输入已支持（单/多输出；`Mean` / `InvStdDev` 的 `stash_type=1` 输出为 float32；`stash_type!=1` 多输出仍报错）；f16 待后续补齐 |
| LRN | ✅ | ✅ | f32 | |
| RMSNormalization | ✅ | ✅ | f32 | SimplifiedLayerNormalization 别名 |
| LpNormalization | ✅ | | f32 | L1 / L2 |
| MeanVarianceNormalization | ✅ | | f32 | axes |

## 形状操作

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Concat | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 支持任意轴 |
| DepthToSpace | ✅ | ✅ | f32 | DCR / CRD 模式 |
| Expand | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | |
| Flatten | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | axis 属性 |
| Reshape | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 零拷贝视图，支持 0 / -1；支持 `allowzero`（opset 14+：`allowzero=1` 时 0 为显式零维；0 与 -1 同用时保留 -1 为未知维；旧版本忽略） |
| SpaceToDepth | ✅ | ✅ | f32 | |
| Split | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 同时支持属性与输入两种形式；opset 18 `num_outputs` 与 `split` 输入互斥校验已支持；`num_outputs > axis size` 按 ONNX reference 处理（末尾 0 块；v17 旧路径不变），并增加 analysis `inferSplit` 输出形状校验 |
| Squeeze | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | opset < 13 / ≥ 13 |
| Tile | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | |
| Transpose | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | |
| Unsqueeze | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | opset < 13 / ≥ 13 |
| Compress | ✅ | | f32 | axis / flatten |
| CenterCropPad | ❌ | | | |
| Col2Im | ❌ | | | |

## 切片 / 索引

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Gather | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 索引类型：i64 i32，支持任意轴 |
| GatherElements | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 索引类型：i64 |
| GatherND | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 索引类型：i64 |
| NonZero | ✅ | ✅ | f32 i64 u8 | 输出：i64 |
| Pad | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | constant / reflect / edge；支持负 pads（裁剪）及裁剪 + padding 组合；opset 18 `axes`（第 4 输入）已支持（旧版本忽略）；`constant_value`（第 3 输入）支持 f32/f64/int32/int64/uint8/int8 并保持 dtype（int64 大值、float64 精度不丢），可与 opset 18 axes 组合；已修复负 pads 下溢 panic；测试 `internal/ops/pad_negative_test.go`、`internal/ops/pad_constant_test.go` |
| ScatterElements | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 索引类型：i32/i64；reduction 版本/取值校验（v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错）；负索引、越界/rank/axis/updates shape/dtype 校验；测试 `scatter_validation_test.go` |
| ScatterND | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 索引类型：i32/i64；接 reduction 版本/取值校验（v<16 携带属性报错；v16/17 none/add/mul；v18 min/max；非法值报错）；测试 `scatter_validation_test.go` |
| Slice | ✅ | ✅ | f32 f64 i32 i64 u8 i8 | 支持负索引 |
| TopK | ✅ | ✅ | f32 | largest / smallest |
| Unique | ✅ | | f32 | 4 个输出（values、indices、inverse、counts） |
| Scatter | ❌ | | | 旧版 API（请使用 ScatterND / ScatterElements） |
| TensorScatter | ❌ | | | |

## 比较 / 逻辑

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| And | ✅ | ✅ | bool(u8) | |
| Equal | ✅ | ✅ | f32 i64 i32 u8 i8 | 输出：bool(u8) |
| Greater | ✅ | ✅ | f32 f64 i32 i64 u8 | 输出：bool(u8) |
| GreaterOrEqual | ✅ | ✅ | f32 f64 i32 i64 u8 | 输出：bool(u8) |
| Less | ✅ | ✅ | f32 f64 i32 i64 u8 | 输出：bool(u8) |
| LessOrEqual | ✅ | ✅ | f32 f64 i32 i64 u8 | 输出：bool(u8) |
| Not | ✅ | ✅ | bool(u8) | |
| Or | ✅ | ✅ | bool(u8) | |
| Where | ✅ | ✅ | cond: u8 / data: f32 f64 i32 i64 u8 i8 | 标量/广播快速路径（里程表增量索引，替代逐元素 3 次 `BroadcastIndex`）；语义不变 |
| Xor | ✅ | | bool(u8) | |

## 归约

> **opset 18 语义：** 10 个 Reduce 算子（ReduceL1、ReduceL2、ReduceLogSum、ReduceLogSumExp、ReduceMax、ReduceMean、ReduceMin、ReduceProd、ReduceSum、ReduceSumSquare）均支持 `noop_with_empty_axes`，并按 opset 18 的 axes 来源优先级处理（axes 输入优先于属性）。

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| ArgMax | ✅ | ✅ | f32 f64 | 输出：i64 |
| ArgMin | ✅ | ✅ | f32 f64 | 输出：i64 |
| CumSum | ✅ | ✅ | f32 f64 i32 i64 | |
| ReduceL1 | ✅ | ✅ | f32 | |
| ReduceL2 | ✅ | ✅ | f32 | |
| ReduceMax | ✅ | ✅ | f32 f64 i32 i64 | keepdims |
| ReduceMean | ✅ | ✅ | f32 f64 | keepdims |
| ReduceMin | ✅ | ✅ | f32 f64 i32 i64 | keepdims |
| ReduceProd | ✅ | ✅ | f32 f64 i32 i64 | |
| ReduceSum | ✅ | ✅ | f32 f64 i32 i64 | keepdims / noop |
| ReduceSumSquare | ✅ | ✅ | f32 | |
| ReduceLogSum | ✅ | | f32 | |
| ReduceLogSumExp | ✅ | | f32 | |

## 数据生成 / 类型转换

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Cast | ✅ | ✅ | f32 f64 i32 i64 i8 u8（bool 以 u8 表示）；**第九批新增 int16/uint16/uint32/uint64 源/目标** | 目标类型：FLOAT / DOUBLE / INT8 / INT32 / INT64 / BOOL / UINT8；补齐 bool（u8）与 u8 源 → INT32 / INT64 / DOUBLE、INT32 / DOUBLE 源 → BOOL；第三批新增 UINT8 目标、f64 → int8、bool 源归一化；**整数→整数按 ONNX/ORT 截断回绕**（v13/v18/v19 均如此，`saturate` 不影响 int→int）；**float→INT8/UINT8 保留项目既有 `saturate` 夹取约定**（与 ORT 的 float→int 回绕不同；`saturate=0` 直接转换，作为已记录偏差写入 `docs/MODEL_SPECIALIZATIONS.zh-CN.md`；目标模型不受影响）；**第九批**：宽整型目标 `uint16`/`int16`/`uint32`/`uint64`（`cast_wide.go` + `unary.go`；`int16`/`uint16`/`uint32`/`uint64` 作为源接入既有目标；float→宽整型保留 saturate 偏差、`uint64 >= 2^64` 特判 `MaxUint64`；`CastLike` 自动支持；f16/bf16 仍显式错误）；测试 `cast_saturate_test.go`、`cast_wide_test.go` |
| CastLike | ✅ | ✅ | （与 Cast 相同） | 以目标张量的 dtype 为准；**第九批自动支持宽整型目标/源** |
| Constant | ✅ | ✅ | f32 f64 i32 i64 | tensor / float / int 属性 |
| ConstantOfShape | ✅ | ✅ | f32 i32 i64 u8 bool | |
| Identity | ✅ | ✅ | 全部类型 | 会被图优化消除 |
| OneHot | ✅ | ✅ | f32 i32 i64 | 索引类型：i64 i32 f32 |
| Range | ✅ | ✅ | f32 i32 i64 | |
| Shape | ✅ | ✅ | 全部类型 | 输出：i64 |
| Size | ✅ | ✅ | 全部类型 | 输出：i64 |

## 随机数生成

本 fork 新增以下 6 个随机算子（实现见 `internal/ops/random.go`，注册于 `internal/ops/opset.go`，单测见 `internal/ops/random_test.go`）。

> **说明：** 随机算子不与 ONNX Runtime 做逐元素数值对比（随机数实现不要求与 ORT 逐位一致），因此下表的 Test 列留空。Go 单元测试校验输出形状、dtype、分布统计与固定 `seed` 可复现性；会话级随机种子行为由 `onnx/random_seed_test.go`、`onnx/random_session_test.go` 覆盖（`WithRandomSeed` 的会话行为见 README）。
>
> 随机算子的 `seed` 属性为 FLOAT；节点自带 `seed` 时优先于会话级派生种子。

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| RandomNormal | ✅ | | f32 f64 | `shape`、`mean`、`scale`、`dtype`、`seed` |
| RandomNormalLike | ✅ | | f32 f64 | 输出形状跟随输入；`mean`、`scale`、`dtype`、`seed`；MeloTTS VITS 所需 |
| RandomUniform | ✅ | | f32 f64 | `shape`、`low`、`high`、`dtype`、`seed` |
| RandomUniformLike | ✅ | | f32 f64 | 输出形状跟随输入；`low`、`high`、`dtype`、`seed` |
| Bernoulli | ✅ | | 输入 f32 f64 → 输出 f32 f64 i32 i64 u8 bool | 按概率生成 0/1；`dtype` 未指定时跟随输入类型；`seed` |
| Multinomial | ✅ | | 输入 f32 f64（2-D）→ 输出 i32 i64 | `sample_size`、`dtype`、`seed`；输出形状 `[batch, sample_size]` |

## 调整尺寸 / 采样

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| GridSample | ✅ | ✅ | f32 | bilinear / nearest，align_corners |
| Resize | ✅ | ✅ | f32 | nearest / linear / cubic，coord_transform；opset 18 的 `axes`、`keep_aspect_ratio_policy`（stretch / not_larger / not_smaller）、`antialias`（linear / cubic）、`exclude_outside=1`（v11+，v10 忽略）、`tf_crop_and_resize` + `roi`（v11+；v10 报错；roi 支持 f32/f64，输入 X 仍 f32；`extrapolation_value`；与 axes / keep_aspect_ratio_policy / antialias / exclude_outside 等组合，常规组合数值对齐 ORT；越界按 ONNX 参考，测试注释记录 ORT 对部分 extrapolation 组合有差异）、`half_pixel_symmetric`（Resize-19；v18 及更早显式版本报错，analysis 为版本冲突；与 stretch / keep_aspect_ratio / scales / axes / nearest / linear / cubic / antialias / exclude_outside / tf_crop 组合，数值对齐 ORT/Reference）、非 4D 可分离插值、v10/11/17/18/19 版本边界与未支持模式显式报错已支持；`half_pixel_symmetric` 不再产生 warning；nearest_mode tie 规则已补齐（`round_prefer_floor` 默认 frac==0.5 取小、`round_prefer_ceil` 取大、`floor`/`ceil`、未知模式报错）；Resize-10 无 `nearest_mode`、nearest 等价 floor/asymmetric、忽略 v10 `nearest_mode` 属性；Upsample-9 共享路径改 asymmetric+floor（scale=2 不变、小数 scale 更正确）；测试 `resize18_test.go`、`resize_nearest_test.go` |
| AffineGrid | ❌ | | | |
| ImageDecoder | ❌ | | | |

## RNN

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| GRU | ✅ | ✅ | f32 | forward / bidirectional |
| LSTM | ✅ | ✅ | f32 | forward |
| RNN | ✅ | ✅ | f32 | Tanh 激活 |

## 控制流

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| If | ✅ | | — | 支持子图执行 |
| Loop | ✅ | ✅ | — | 支持迭代子图执行 |
| Scan | ✅ | ✅ | — | 支持顺序子图执行 |

## 目标检测

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| NonMaxSuppression | ✅ | ✅ | f32 | center_point_box |
| DeformConv | ✅ | | f32 | 双线性插值，支持 mask |
| MaxRoiPool | ✅ | | f32 | pooled_shape / spatial_scale |
| RoiAlign | ✅ | | f32 | avg / max 模式，双线性 |

## Transformer

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| Attention | ✅ | | f32 | com.microsoft 域（保留默认域别名），多头 |
| RotaryEmbedding | ✅ | | f32 | com.microsoft 域（保留默认域别名）；BxSxNxH，cos / sin 缓存 |

## 量化

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| DequantizeLinear | ✅ | ✅ | 输入：u8 i8 f32 → 输出：f32 | 逐轴 |
| QuantizeLinear | ✅ | ✅ | 输入：f32 → 输出：u8 | |
| QLinearConv | ✅ | | u8→f32→u8 | 反量化 → 卷积 → 量化 |
| QLinearMatMul | ✅ | | u8→f32→u8 | 反量化 → 矩阵乘 → 量化 |
| DynamicQuantizeLinear | ✅ | | 输入：f32 → u8, f32, u8 | 自动计算 min / max |
| ConvInteger | ❌ | | | |
| MatMulInteger | ✅ | | u8 i8 → i32 | **部分支持**：A 为 N-D、B 为 2-D，A/B 同为 u8 或同为 i8；零点（`a_zero_point` / `b_zero_point`）仅支持标量 u8/i8；N-D B 广播与逐通道零点尚未完整支持（待后续补齐）；已覆盖 SenseVoice INT8 所需形式；纯 Go 快速路径：int32 累加、去掉逐元素减 bZP、4 行共享 B、4 路展开、按 4 行任务组并行（KernelConfig 尊重 `UseParallelOps` / `MaxThreads`）、小 M 列切块（默认构建生效）；**uint8 AVX2 SIMD**（`GOEXPERIMENT=simd` + amd64；4 行×16 列、`Uint16x16.Mul` + 2×`Uint32x8` 累加；普通层整块打包上限 **1MB**，`ctc_lo` 等大 B 按列块流水打包（缓冲 ≤512KB，pool 复用，**不分配 12.8MB**）；末尾 0–15 列纯 Go 补齐；尾 1/2/3 行用 1 行 SIMD 内核 `matmulIntegerSIMD1Uint8`；int8 signed 仍纯 Go）；`binaryOp`/Cast 分配优化未改；测试 `matmul_integer_test.go`（含 SIMD/小 M/并行开关/`ctc_lo` 列块与列尾） |

## 检查

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| IsInf | ✅ | ✅ | f32 f64 | 输出：bool(u8) |
| IsNaN | ✅ | ✅ | f32 f64 | 输出：bool(u8) |

## 信号处理

| 算子 | Go | Test | 类型 | 备注 |
|---|---|---|---|---|
| DFT | ✅ | | f32 | onesided / inverse |
| MelWeightMatrix | ✅ | | f32 | Hz-Mel 滤波器组生成 |
| STFT | ✅ | | f32 | onesided / window |
| BlackmanWindow | ❌ | | | |
| HammingWindow | ❌ | | | |
| HannWindow | ❌ | | | |

## 暂不计划支持

作为推理运行时优先级较低的算子。原列于此的 6 个随机算子（Bernoulli、Multinomial、RandomNormal、RandomNormalLike、RandomUniform、RandomUniformLike）已实现，已移至“随机数生成”一节。

| 算子 | Go | 原因 |
|---|---|---|
| ConcatFromSequence | ❌ | 序列类型 |
| Optional | ❌ | Optional 类型 |
| OptionalGetElement | ❌ | Optional 类型 |
| OptionalHasElement | ❌ | Optional 类型 |
| ReverseSequence | ❌ | 序列类型 |
| SequenceAt | ❌ | 序列类型 |
| SequenceConstruct | ❌ | 序列类型 |
| SequenceEmpty | ❌ | 序列类型 |
| SequenceErase | ❌ | 序列类型 |
| SequenceInsert | ❌ | 序列类型 |
| SequenceLength | ❌ | 序列类型 |
| SequenceMap | ❌ | 序列类型 |
| SplitToSequence | ❌ | 序列类型 |
| NegativeLogLikelihoodLoss | ❌ | 损失函数 |
| SoftmaxCrossEntropyLoss | ❌ | 损失函数 |
| RegexFullMatch | ❌ | 字符串 / NLP |
| StringConcat | ❌ | 字符串 / NLP |
| StringNormalizer | ❌ | 字符串 / NLP |
| StringSplit | ❌ | 字符串 / NLP |
| TfIdfVectorizer | ❌ | 字符串 / NLP |
