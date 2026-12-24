package analysis

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ops"
)

// OpsetPolicy 控制 opset/domain 兼容性校验的严格程度与检查范围。
// 默认策略（DefaultOpsetPolicy）会把"不支持算子/域、缺少 opset 信息、
// 声明与用法明显矛盾、算子版本低于引入版本"作为致命错误；可通过
// Enforce=false 降级为 warning（兼容旧行为），或用 MaxDefaultOpset 限制
// 默认域允许的最大 opset（默认 0 = 不限制，因此不会拒绝 Gelu(opset 20) 等模型）。
type OpsetPolicy struct {
	// Enforce 为 true 时致命问题进入 Errors；为 false 时所有诊断都降级到 Warnings。
	Enforce bool
	// MaxDefaultOpset > 0 时检查模型默认域 opset 上限；0 表示不限制。
	// 注意：把 MaxDefaultOpset 设为 18 会拒绝现有 opset 20 的 Gelu 测试模型，
	// 是否启用由接入方决定；EnforceMaxOpset=false 时超限仅产生 warning。
	MaxDefaultOpset int64
	// EnforceMaxOpset 为 true 时，超过 MaxDefaultOpset 记为致命错误；否则仅 warning。
	EnforceMaxOpset bool
	// RequireDefaultOpsetImport 要求模型 opset_import 中存在默认域条目（ONNX 规范要求）。
	RequireDefaultOpsetImport bool
	// RequireNodeDomainOpsetImport 要求节点所属 domain 均有对应的 opset_import 条目。
	RequireNodeDomainOpsetImport bool
	// CheckUnsupportedOps 检查节点的 domain 与算子是否已注册/实现。
	CheckUnsupportedOps bool
	// CheckNodeVersions 检查节点 OpsetVersion 与模型声明是否一致（缺失/不匹配均报错）。
	CheckNodeVersions bool
	// CheckMinVersions 检查算子是否在声明的 opset 版本中已存在（如 Mish 需 >= 18）。
	CheckMinVersions bool
	// CheckUsage 检查 opset 相关的属性/输入形态矛盾（如 18 的 Reduce 仍用 axes 属性）以及
	// 当前实现尚不支持的 opset 18 语义（后者仅 warning）。
	CheckUsage bool
}

// DefaultOpsetPolicy 返回推荐的严格策略：致命问题报错，不限制最大 opset。
func DefaultOpsetPolicy() OpsetPolicy {
	return OpsetPolicy{
		Enforce:                      true,
		MaxDefaultOpset:              0,
		EnforceMaxOpset:              false,
		RequireDefaultOpsetImport:    true,
		RequireNodeDomainOpsetImport: true,
		CheckUnsupportedOps:          true,
		CheckNodeVersions:            true,
		CheckMinVersions:             true,
		CheckUsage:                   true,
	}
}

// LenientOpsetPolicy 返回兼容策略：与默认策略同范围，但所有问题只作为 warning。
// 旧的 ValidateOpsetCompatibility 接口使用该策略，避免破坏既有调用方。
func LenientOpsetPolicy() OpsetPolicy {
	p := DefaultOpsetPolicy()
	p.Enforce = false
	p.EnforceMaxOpset = false
	return p
}

// WithEnforce 返回设置 Enforce 后的策略副本。
func (p OpsetPolicy) WithEnforce(enforce bool) OpsetPolicy {
	p.Enforce = enforce
	return p
}

// WithMaxDefaultOpset 返回设置默认域最大 opset 的策略副本。
// fatal 为 true 时超限为致命错误，否则仅 warning；max<=0 表示不限制。
func (p OpsetPolicy) WithMaxDefaultOpset(max int64, fatal bool) OpsetPolicy {
	p.MaxDefaultOpset = max
	p.EnforceMaxOpset = fatal && max > 0
	return p
}

// OpsetIssue 描述一条 opset/domain 兼容性问题。
type OpsetIssue struct {
	Code    string // 稳定错误码，供调用方/测试做策略判断，如 "opset/unsupported-op"
	Node    string // 相关节点名（模型级问题为空）
	Domain  string // 归一化后的 domain（默认域为空串）
	OpType  string // 算子类型（模型级问题为空）
	Opset   int64  // 相关 opset 版本；未知为 0
	Message string // 人类可读说明
}

// String 返回适合日志/错误输出的一行描述。
func (i OpsetIssue) String() string {
	var b strings.Builder
	b.WriteString(i.Code)
	b.WriteString(": ")
	if i.Node != "" {
		fmt.Fprintf(&b, "node %q ", i.Node)
	}
	op := i.OpType
	if i.Domain != "" && op != "" {
		op = i.Domain + "::" + op
	}
	if op != "" {
		fmt.Fprintf(&b, "(%s) ", op)
	}
	if i.Opset > 0 {
		fmt.Fprintf(&b, "[opset %d] ", i.Opset)
	}
	b.WriteString(i.Message)
	return b.String()
}

// OpsetReport 是一次模型 opset/domain 校验的结果。
// Errors 为致命问题（Enforce=true 时），Warnings 为可恢复提示或降级后的问题。
type OpsetReport struct {
	Errors   []OpsetIssue
	Warnings []OpsetIssue
}

// Err 把 Errors 聚合为一个 error；无致命问题时返回 nil。
// 接入建议：
//
//	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
//	if err := report.Err(); err != nil { return nil, fmt.Errorf("engine: %w", err) }
//	warnings = report.WarningStrings()
func (r OpsetReport) Err() error {
	if len(r.Errors) == 0 {
		return nil
	}
	return fmt.Errorf("analysis: opset/domain validation failed (%d error(s)):\n%s",
		len(r.Errors), strings.Join(r.ErrorStrings(), "\n"))
}

// ErrorStrings 返回所有致命问题的字符串形式。
func (r OpsetReport) ErrorStrings() []string {
	return issueStrings(r.Errors)
}

// WarningStrings 返回所有 warning 的字符串形式。
func (r OpsetReport) WarningStrings() []string {
	return issueStrings(r.Warnings)
}

func issueStrings(issues []OpsetIssue) []string {
	if len(issues) == 0 {
		return nil
	}
	out := make([]string, len(issues))
	for i, issue := range issues {
		out[i] = issue.String()
	}
	return out
}

// opsetMinVersion 定义默认域算子首次出现的 opset 版本（依据 ONNX schema history）。
// 模型声明的 opset 低于该值时算子在该版本并不存在，属于"声明与使用矛盾"。
// 仅列出 >= 9 或与常见旧模型/测试相关的条目；未列出的算子不做最低版本判断。
var opsetMinVersion = map[string]int64{
	"Where":                     9,
	"Sign":                      9,
	"IsNaN":                     9,
	"Erf":                       9,
	"ConstantOfShape":           9,
	"OneHot":                    9,
	"Compress":                  9,
	"NonZero":                   9,
	"EyeLike":                   9,
	"IsInf":                     10,
	"NonMaxSuppression":         10,
	"Mod":                       10,
	"MatMulInteger":             10,
	"QuantizeLinear":            10,
	"DequantizeLinear":          10,
	"QLinearConv":               10,
	"QLinearMatMul":             10,
	"ConvInteger":               10,
	"RoiAlign":                  10,
	"ReverseSequence":           10,
	"StringNormalizer":          10,
	"Resize":                    10,
	"DynamicQuantizeLinear":     11,
	"CumSum":                    11,
	"Range":                     11,
	"Round":                     11,
	"Det":                       11,
	"GatherElements":            11,
	"GatherND":                  11,
	"ScatterElements":           11,
	"ScatterND":                 11,
	"SequenceLength":            11,
	"Einsum":                    12,
	"NegativeLogLikelihoodLoss": 12,
	"SoftmaxCrossEntropyLoss":   12,
	"Trilu":                     14,
	"HardSwish":                 14,
	"Optional":                  15,
	"Bernoulli":                 15,
	"CastLike":                  15,
	"GridSample":                16,
	"LayerNormalization":        17,
	"DFT":                       17,
	"STFT":                      17,
	"MelWeightMatrix":           17,
	"Mish":                      18,
	"GroupNormalization":        18,
	"BitwiseAnd":                18,
	"BitwiseNot":                18,
	"BitwiseOr":                 18,
	"BitwiseXor":                18,
	"Gelu":                      20,
}

// 各 Reduce 算子的 axes 从属性迁移到输入的 opset 版本。
// ReduceSum 在 13 迁移，其余 Reduce 在 18 迁移（ReduceMax 另有 12/20 的版本修订，但不影响此处阈值）。
const (
	reduceSumAxesInputSince       = 13
	reduceOtherAxesInputSince     = 18
	squeezeAxesInputSince         = 13
	padInputsSince                = 11
	padAxesInputSince             = 18
	sliceInputsSince              = 10
	splitInputsSince              = 13
	splitNumOutputsSince          = 18
	resizeInputsSince             = 11
	resizeNewAttrsSince           = 18
	resizeHalfPixelSymmetricSince = 19
	clipInputsSince               = 11
	topkInputsSince               = 10
	reshapeAllowZeroSince         = 14
)

// isReduceOp 判断是否为 ONNX 默认域 Reduce 家族（不含 ReduceSum，后者阈值不同）。
func isReduceOp(op string) bool {
	switch op {
	case "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceSumSquare",
		"ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp":
		return true
	}
	return false
}

// knownDomainOps 缓存 RegisterAll 的注册结果：domain -> op 集合。
var (
	knownDomainOpsOnce sync.Once
	knownDomainOps     map[string]map[string]struct{}
)

func loadKnownDomainOps() map[string]map[string]struct{} {
	knownDomainOpsOnce.Do(func() {
		raw := ops.RegisteredOpDomains()
		knownDomainOps = make(map[string]map[string]struct{}, len(raw))
		for domain, opNames := range raw {
			set := make(map[string]struct{}, len(opNames))
			for _, name := range opNames {
				set[name] = struct{}{}
			}
			knownDomainOps[domain] = set
		}
	})
	return knownDomainOps
}

// opsetChecker 聚集一次校验所需的上下文，避免在递归中反复查表。
type opsetChecker struct {
	policy          OpsetPolicy
	report          OpsetReport
	seen            map[string]bool // 去重 key：同类问题只报告一次，避免大模型刷屏
	imports         map[string]opsetImportInfo
	rawOpsetDomains []string // 归一化后 domain 的首次出现顺序（稳定诊断顺序）
	known           map[string]map[string]struct{}
}

// opsetImportInfo 保存某个归一化 domain 的导入信息。
type opsetImportInfo struct {
	version  int64 // 首次出现的版本（冲突/重复时另有诊断）
	versions map[int64]int
	count    int
}

// newOpsetChecker 初始化校验上下文。
func newOpsetChecker(g *ir.Graph, policy OpsetPolicy) *opsetChecker {
	c := &opsetChecker{
		policy:  policy,
		seen:    make(map[string]bool),
		imports: make(map[string]opsetImportInfo),
		known:   loadKnownDomainOps(),
	}
	for _, oi := range g.Opsets {
		domain := ir.CanonicalDomain(oi.Domain)
		info, ok := c.imports[domain]
		if !ok {
			info = opsetImportInfo{version: oi.Version, versions: make(map[int64]int)}
			c.rawOpsetDomains = append(c.rawOpsetDomains, domain)
		}
		info.count++
		info.versions[oi.Version]++
		c.imports[domain] = info
	}
	return c
}

// emit 记录一条诊断：fatal 且策略 Enforce 时进入 Errors，否则进入 Warnings。
// dedupeKey 非空时对同类问题去重（保留首次报告）。
func (c *opsetChecker) emit(fatal bool, dedupeKey string, issue OpsetIssue) {
	if dedupeKey != "" {
		if c.seen[dedupeKey] {
			return
		}
		c.seen[dedupeKey] = true
	}
	if fatal && c.policy.Enforce {
		c.report.Errors = append(c.report.Errors, issue)
		return
	}
	c.report.Warnings = append(c.report.Warnings, issue)
}

// checkImports 校验模型级 opset_import：重复/冲突、非法版本、默认域缺失、默认域上限。
func (c *opsetChecker) checkImports() {
	// 按归一化 domain 首次出现顺序处理，保证诊断顺序稳定；若没有导入则退化为排序。
	order := c.rawOpsetDomains
	if len(order) == 0 {
		for d := range c.imports {
			order = append(order, d)
		}
		sort.Strings(order)
	}

	for _, domain := range order {
		info := c.imports[domain]
		if info.count > 1 {
			versions := make([]int64, 0, len(info.versions))
			for v := range info.versions {
				versions = append(versions, v)
			}
			sort.Slice(versions, func(i, j int) bool { return versions[i] < versions[j] })
			if len(versions) > 1 {
				c.emit(true, "conflicting-import|"+domain,
					OpsetIssue{Code: "opset/conflicting-import", Domain: domain,
						Message: fmt.Sprintf("domain %s is imported with conflicting versions %v; opset semantics are ambiguous", displayDomain(domain), versions)})
			} else {
				c.emit(false, "duplicate-import|"+domain,
					OpsetIssue{Code: "opset/duplicate-import", Domain: domain, Opset: info.version,
						Message: fmt.Sprintf("domain %s is imported %d times with the same version %d; duplicates are ignored", displayDomain(domain), info.count, info.version)})
			}
		}
		for version := range info.versions {
			if version <= 0 {
				c.emit(true, "invalid-version|"+domain+"|"+strconv.FormatInt(version, 10),
					OpsetIssue{Code: "opset/invalid-version", Domain: domain, Opset: version,
						Message: fmt.Sprintf("domain %s has invalid opset version %d (must be >= 1)", displayDomain(domain), version)})
			}
		}
	}

	defaultInfo, hasDefault := c.imports[""]
	if !hasDefault {
		if c.policy.RequireDefaultOpsetImport {
			c.emit(true, "", OpsetIssue{Code: "opset/missing-default-import",
				Message: "model opset_import has no entry for the default ONNX domain (\"\" or alias \"ai.onnx\")"})
		}
	} else if c.policy.MaxDefaultOpset > 0 && defaultInfo.version > c.policy.MaxDefaultOpset {
		c.emit(c.policy.EnforceMaxOpset, "max-opset|"+strconv.FormatInt(defaultInfo.version, 10),
			OpsetIssue{Code: "opset/max-opset-exceeded", Domain: "", Opset: defaultInfo.version,
				Message: fmt.Sprintf("default-domain opset %d exceeds policy maximum %d", defaultInfo.version, c.policy.MaxDefaultOpset)})
	}
}

// checkGraph 递归校验图及其子图中的所有节点。
// 子图共享模型级 opsets（已在 IR 层继承），因此这里只重复节点级检查，不重复导入级检查。
func (c *opsetChecker) checkGraph(g *ir.Graph) {
	if g == nil {
		return
	}
	for _, node := range g.Nodes {
		c.checkNode(node)
	}
	for _, node := range g.Nodes {
		for _, attrName := range sortedAttrNames(node.Attrs) {
			ag, ok := node.Attrs[attrName].(*ir.AttrGraph)
			if !ok || ag == nil || ag.Value == nil {
				continue
			}
			c.checkGraph(ag.Value)
		}
	}
}

// sortedAttrNames 返回按名字排序的属性键，保证子图遍历顺序稳定。
func sortedAttrNames(attrs map[string]ir.AttrValue) []string {
	if len(attrs) == 0 {
		return nil
	}
	names := make([]string, 0, len(attrs))
	for name := range attrs {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// checkNode 校验单个节点的 domain/opset/算子支持/版本/用法。
func (c *opsetChecker) checkNode(node *ir.Node) {
	domain := ir.CanonicalDomain(node.Domain)
	version := node.OpsetVersion
	info, imported := c.imports[domain]

	// 1) 版本信息完整性（缺少导入、节点版本缺失/不一致）。
	if imported {
		if c.policy.CheckNodeVersions {
			if version <= 0 {
				c.emit(true, "node-version-missing|"+node.Name+"|"+domain,
					OpsetIssue{Code: "opset/node-version-missing", Node: node.Name, Domain: domain, OpType: node.OpType,
						Message: fmt.Sprintf("node has no resolved opset version (domain %s is imported with opset %d)",
							displayDomain(domain), info.version)})
			} else if version != info.version {
				c.emit(true, "node-version-mismatch|"+node.Name+"|"+domain,
					OpsetIssue{Code: "opset/node-version-mismatch", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version,
						Message: fmt.Sprintf("node opset %d differs from model opset_import %d for domain %s",
							version, info.version, displayDomain(domain))})
			}
		}
	} else if domain != "" && c.policy.RequireNodeDomainOpsetImport {
		// 默认域缺失在 checkImports 已报告一次，这里只对非默认域按 domain 报一次。
		c.emit(true, "domain-missing-import|"+domain,
			OpsetIssue{Code: "opset/domain-missing-import", Node: node.Name, Domain: domain, OpType: node.OpType,
				Message: fmt.Sprintf("model uses domain %q but opset_import has no entry for it", domain)})
	}

	// 2) 算子/域支持（注册表驱动；domain 归一化后查 com.microsoft:: / ai.onnx.ml:: 等带域键）。
	if c.policy.CheckUnsupportedOps {
		domainOps, domainKnown := c.known[domain]
		if !domainKnown {
			c.emit(true, "unsupported-domain|"+domain,
				OpsetIssue{Code: "opset/unsupported-domain", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version,
					Message: fmt.Sprintf("domain %q is not supported by this runtime (supported: %s)", domain, c.supportedDomainsString())})
			return
		}
		if _, opKnown := domainOps[node.OpType]; !opKnown {
			c.emit(true, "unsupported-op|"+domain+"|"+node.OpType,
				OpsetIssue{Code: "opset/unsupported-op", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version,
					Message: fmt.Sprintf("operator %q in domain %s is not registered/implemented", node.OpType, displayDomain(domain))})
			return
		}
	}

	// 3) 默认域的版本与用法检查：非默认域（ai.onnx.ml / com.microsoft）无默认域 schema 语义，
	// 且当前 opset 语义分派只针对默认域，故仅对默认域执行。
	if domain != "" || version <= 0 {
		return
	}

	if c.policy.CheckMinVersions {
		if minVer, ok := opsetMinVersion[node.OpType]; ok && version < minVer {
			c.emit(true, "op-version-too-low|"+node.OpType+"|"+strconv.FormatInt(version, 10),
				OpsetIssue{Code: "opset/op-version-too-low", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version,
					Message: fmt.Sprintf("operator %s requires opset >= %d, but the model declares opset %d", node.OpType, minVer, version)})
		}
	}
	if c.policy.CheckUsage {
		c.checkUsage(node, version, domain)
	}
}

// checkUsage 检查"属性/输入形态"随 opset 迁移产生的明显矛盾，并给出当前实现
// 尚未覆盖的 opset 18 语义 warning。
func (c *opsetChecker) checkUsage(node *ir.Node, version int64, domain string) {
	hasAttr := func(names ...string) bool {
		for _, name := range names {
			if _, ok := node.Attrs[name]; ok {
				return true
			}
		}
		return false
	}
	hasInput := func(idx int) bool {
		return idx >= 0 && idx < len(node.Inputs) && node.Inputs[idx] != ""
	}
	// conflict 记录致命"声明与用法矛盾"：同一节点的同一类问题只报一次。
	conflict := func(detail string) {
		c.emit(true, "usage-conflict|"+node.Name+"|"+node.OpType+"|"+detail,
			OpsetIssue{Code: "opset/usage-conflict", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version, Message: detail})
	}
	// unsupported 记录可恢复 warning：规范用法合法，但当前 kernel 未实现该语义/形态。
	unsupported := func(detail string) {
		c.emit(false, "unsupported-semantics|"+node.Name+"|"+node.OpType+"|"+detail,
			OpsetIssue{Code: "opset/unsupported-semantics", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version, Message: detail})
	}

	switch {
	case node.OpType == "ReduceSum":
		c.checkReduceAxes(node, version, reduceSumAxesInputSince, conflict)
	case isReduceOp(node.OpType):
		c.checkReduceAxes(node, version, reduceOtherAxesInputSince, conflict)

	case node.OpType == "Squeeze" || node.OpType == "Unsqueeze":
		if version >= squeezeAxesInputSince {
			if hasAttr("axes") {
				conflict(fmt.Sprintf("%s opset %d takes axes as the second input; the 'axes' attribute was removed at opset 13", node.OpType, version))
			}
		} else if hasInput(1) {
			conflict(fmt.Sprintf("%s opset %d takes axes from the 'axes' attribute; the second input is only valid from opset 13", node.OpType, version))
		}

	case node.OpType == "Pad":
		if version >= padInputsSince {
			if hasAttr("pads") || hasAttr("value") {
				conflict(fmt.Sprintf("Pad opset %d takes pads/constant_value as inputs; attributes 'pads'/'value' are invalid from opset 11", version))
			}
		} else if hasInput(1) || hasInput(2) {
			conflict(fmt.Sprintf("Pad opset %d takes pads/value from attributes; input form is only valid from opset 11", version))
		}
		if hasInput(3) && version < padAxesInputSince {
			conflict(fmt.Sprintf("Pad opset %d has no axes input (the 4th input was added in opset 18)", version))
		}

	case node.OpType == "Slice":
		if version >= sliceInputsSince {
			if hasAttr("starts", "ends", "axes") {
				conflict(fmt.Sprintf("Slice opset %d takes starts/ends/axes/steps as inputs; attributes are invalid from opset 10", version))
			}
		} else if hasInput(1) || hasInput(2) || hasInput(3) {
			conflict(fmt.Sprintf("Slice opset %d takes starts/ends/axes from attributes; input form is only valid from opset 10", version))
		}

	case node.OpType == "Split":
		if version >= splitInputsSince {
			if hasAttr("split") {
				conflict(fmt.Sprintf("Split opset %d takes split sizes as the second input; the 'split' attribute was removed at opset 13", version))
			}
		} else if hasInput(1) {
			conflict(fmt.Sprintf("Split opset %d takes the 'split' attribute; the second input is only valid from opset 13", version))
		}
		if hasAttr("num_outputs") {
			if version < splitNumOutputsSince {
				conflict(fmt.Sprintf("Split opset %d has no 'num_outputs' attribute (added in opset 18)", version))
			} else {
				if hasInput(1) {
					conflict("Split opset 18 must specify either the 'split' input or the 'num_outputs' attribute, not both")
				}
				n := node.GetAttrInt("num_outputs", 0)
				if n <= 0 {
					conflict("Split num_outputs must be positive")
				} else if len(node.Outputs) > 0 && int64(len(node.Outputs)) != n {
					conflict(fmt.Sprintf("Split num_outputs=%d does not match %d declared outputs", n, len(node.Outputs)))
				}
			}
		}

	case node.OpType == "ConvTranspose":
		autoPad := "NOTSET"
		if hasAttr("auto_pad") {
			autoPad = node.GetAttrString("auto_pad", "NOTSET")
			if autoPad == "" {
				autoPad = "NOTSET"
			}
			switch autoPad {
			case "NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID":
			default:
				conflict(fmt.Sprintf("ConvTranspose has invalid auto_pad %q", autoPad))
			}
			if autoPad != "NOTSET" && hasAttr("pads") {
				conflict(fmt.Sprintf("ConvTranspose pads attribute cannot be used together with auto_pad=%s", autoPad))
			}
		}
		if hasAttr("output_shape") {
			vals := node.GetAttrInts("output_shape", nil)
			if len(vals) == 0 {
				conflict("ConvTranspose output_shape must not be empty")
			}
			for i, v := range vals {
				if v <= 0 {
					conflict(fmt.Sprintf("ConvTranspose output_shape[%d]=%d must be positive", i, v))
				}
			}
			if autoPad == "VALID" && autoPad != "NOTSET" {
				conflict("ConvTranspose output_shape cannot be combined with auto_pad=VALID")
			}
		}

	case node.OpType == "GroupNormalization":
		if hasAttr("stash_type") {
			if version > 0 && version < 21 {
				conflict(fmt.Sprintf("GroupNormalization stash_type attribute requires opset >= 21 (got opset %d)", version))
			} else if st := node.GetAttrInt("stash_type", 1); st != 1 {
				unsupported(fmt.Sprintf("GroupNormalization stash_type=%d is not supported by the runtime (only 1/float32)", st))
			}
		}

	case node.OpType == "ScatterElements", node.OpType == "ScatterND":
		if hasAttr("reduction") {
			if version > 0 && version < 16 {
				conflict(fmt.Sprintf("%s opset %d has no 'reduction' attribute (added in opset 16)", node.OpType, version))
			} else {
				r := node.GetAttrString("reduction", "none")
				switch r {
				case "none", "add", "mul":
				case "min", "max":
					if version > 0 && version < 18 {
						conflict(fmt.Sprintf("%s reduction=%q requires opset >= 18", node.OpType, r))
					}
				default:
					conflict(fmt.Sprintf("%s has invalid reduction %q", node.OpType, r))
				}
			}
		}

	case node.OpType == "Resize":
		if version <= 10 {
			if hasAttr("coordinate_transformation_mode", "nearest_mode", "cubic_coeff_a", "exclude_outside", "extrapolation_value", "antialias", "axes", "keep_aspect_ratio_policy") {
				conflict(fmt.Sprintf("Resize opset %d must not carry coordinate/interpolation attributes that were introduced in opset 11+", version))
			}
			if hasInput(2) {
				conflict(fmt.Sprintf("Resize opset %d takes only X and scales; roi/scales/sizes 4-input form is only valid from opset 11", version))
			}
		} else {
			// axes/antialias/keep_aspect_ratio_policy 自 opset 18 引入；旧版本带这些属性为用法矛盾。
			if version < resizeNewAttrsSince && hasAttr("axes", "antialias", "keep_aspect_ratio_policy") {
				conflict(fmt.Sprintf("Resize opset %d has no axes/antialias/keep_aspect_ratio_policy attributes (added in opset 18)", version))
			}
			// half_pixel_symmetric 自 Resize-19 引入；v11-18 使用该坐标模式为版本冲突。
			if cm := node.GetAttrString("coordinate_transformation_mode", ""); cm == "half_pixel_symmetric" && version < resizeHalfPixelSymmetricSince {
				conflict("Resize coordinate_transformation_mode=half_pixel_symmetric requires opset >= 19")
			}
			// 运行时已实现 axes/keep_aspect_ratio_policy/antialias/exclude_outside/tf_crop_and_resize/half_pixel_symmetric；
			// 仅对仍会返回显式运行时错误的组合给出可恢复 warning。
			if hasAttr("antialias") && node.GetAttrInt("antialias", 0) != 0 && node.GetAttrString("mode", "nearest") == "nearest" {
				unsupported("Resize antialias=1 with mode=nearest is rejected by the runtime (antialias applies only to linear/cubic)")
			}
		}

	case node.OpType == "Reshape":
		if hasAttr("allowzero") && version < reshapeAllowZeroSince {
			conflict(fmt.Sprintf("Reshape opset %d has no 'allowzero' attribute (added in opset 14)", version))
		}

	case node.OpType == "Clip":
		if version >= clipInputsSince {
			if hasAttr("min", "max") {
				conflict(fmt.Sprintf("Clip opset %d takes min/max as inputs; attributes 'min'/'max' were removed at opset 11", version))
			}
		} else if hasInput(1) || hasInput(2) {
			conflict(fmt.Sprintf("Clip opset %d takes min/max from attributes; input form is only valid from opset 11", version))
		}

	case node.OpType == "TopK":
		if version >= topkInputsSince {
			if hasAttr("k") {
				conflict(fmt.Sprintf("TopK opset %d takes k as the second input; the 'k' attribute was removed at opset 10", version))
			}
		} else if hasInput(1) {
			conflict(fmt.Sprintf("TopK opset %d takes k from the 'k' attribute; the second input is only valid from opset 10", version))
		}

	case node.OpType == "Softmax" || node.OpType == "LogSoftmax":
		// 旧行为提醒：opset <13 的默认轴是 1（flatten 语义），与 13+ 的 -1 不同。
		// 这是合法用法，仅在未显式给 axis 时提示，避免静默歧义。
		if version < 13 && !hasAttr("axis") {
			c.emit(false, "",
				OpsetIssue{Code: "opset/legacy-softmax-default", Node: node.Name, Domain: domain, OpType: node.OpType, Opset: version,
					Message: fmt.Sprintf("%s opset %d < 13 without 'axis': default axis=1 (flatten mode) is used", node.OpType, version)})
		}

	}
}

// checkReduceAxes 校验 Reduce 家族 axes 属性/输入形态与 opset 阈值是否一致。
func (c *opsetChecker) checkReduceAxes(node *ir.Node, version, since int64, conflict func(string)) {
	_, hasAxesAttr := node.Attrs["axes"]
	hasAxesInput := len(node.Inputs) > 1 && node.Inputs[1] != ""
	if version >= since {
		if hasAxesAttr {
			conflict(fmt.Sprintf("%s opset %d takes axes as the second input; the 'axes' attribute is invalid from opset %d", node.OpType, version, since))
		}
	} else {
		if hasAxesInput {
			conflict(fmt.Sprintf("%s opset %d takes axes from the 'axes' attribute; axes input is only valid from opset %d", node.OpType, version, since))
		}
		if _, hasNoop := node.Attrs["noop_with_empty_axes"]; hasNoop {
			conflict(fmt.Sprintf("%s opset %d has no 'noop_with_empty_axes' attribute (introduced in opset %d)", node.OpType, version, since))
		}
	}
}

// supportedDomainsString 返回排序后的受支持 domain 列表（用于错误信息）。
func (c *opsetChecker) supportedDomainsString() string {
	domains := make([]string, 0, len(c.known))
	for d := range c.known {
		domains = append(domains, displayDomain(d))
	}
	sort.Strings(domains)
	return strings.Join(domains, ", ")
}

// displayDomain 把空串默认域显示为 "(default)"，便于错误信息阅读。
func displayDomain(domain string) string {
	if domain == "" {
		return "(default)"
	}
	return domain
}

// ValidateModelOpsets 对图（含子图）做 opset/domain 兼容性校验，并区分致命错误与 warning。
// 这是供 Session 加载期接入的新 API：默认策略下 Errors 为致命问题，Warnings 为可恢复提示。
// 注意：默认不限制 opset 上限（MaxDefaultOpset=0），因此 opset 20 的 Gelu 等模型不会被拒绝；
// 如需强制 18 上限，请显式使用 WithMaxDefaultOpset(18, true)，并注意现有测试模型。
func ValidateModelOpsets(g *ir.Graph, policy OpsetPolicy) OpsetReport {
	if g == nil {
		issue := OpsetIssue{Code: "opset/nil-graph", Message: "nil graph"}
		if policy.Enforce {
			return OpsetReport{Errors: []OpsetIssue{issue}}
		}
		return OpsetReport{Warnings: []OpsetIssue{issue}}
	}
	c := newOpsetChecker(g, policy)
	c.checkImports()
	c.checkGraph(g)

	less := func(a, b OpsetIssue) bool {
		if a.Node != b.Node {
			return a.Node < b.Node
		}
		if a.Domain != b.Domain {
			return a.Domain < b.Domain
		}
		if a.OpType != b.OpType {
			return a.OpType < b.OpType
		}
		if a.Opset != b.Opset {
			return a.Opset < b.Opset
		}
		if a.Code != b.Code {
			return a.Code < b.Code
		}
		return a.Message < b.Message
	}
	sort.SliceStable(c.report.Errors, func(i, j int) bool { return less(c.report.Errors[i], c.report.Errors[j]) })
	sort.SliceStable(c.report.Warnings, func(i, j int) bool { return less(c.report.Warnings[i], c.report.Warnings[j]) })
	return c.report
}

// ValidateOpsetCompatibility 是旧版兼容入口：返回 warning 字符串，不返回致命错误。
// 新接入代码应使用 ValidateModelOpsets（默认策略）并将 Errors 作为加载期错误。
func ValidateOpsetCompatibility(g *ir.Graph) []string {
	return ValidateModelOpsets(g, LenientOpsetPolicy()).WarningStrings()
}
