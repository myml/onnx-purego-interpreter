package analysis_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/analysis"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
)

// ---- 测试辅助 ----

func testOpset(domain string, version int64) ir.OpsetImport {
	return ir.OpsetImport{Domain: domain, Version: version}
}

func testNodeOutputs(name, op, domain string, version int64, attrs map[string]ir.AttrValue, nOut int, inputs ...string) *ir.Node {
	if attrs == nil {
		attrs = map[string]ir.AttrValue{}
	}
	outs := make([]string, nOut)
	for i := range outs {
		outs[i] = fmt.Sprintf("%s_out%d", name, i)
	}
	return &ir.Node{
		Name:         name,
		OpType:       op,
		Domain:       domain,
		OpsetVersion: version,
		Inputs:       inputs,
		Outputs:      outs,
		Attrs:        attrs,
	}
}

func testNode(name, op, domain string, version int64, attrs map[string]ir.AttrValue, inputs ...string) *ir.Node {
	return testNodeOutputs(name, op, domain, version, attrs, 1, inputs...)
}

func testGraph(opsets []ir.OpsetImport, nodes ...*ir.Node) *ir.Graph {
	return &ir.Graph{Opsets: opsets, Nodes: nodes}
}

func testInt(v int64) ir.AttrValue           { return ir.AttrInt{Value: v} }
func testInts(v ...int64) ir.AttrValue       { return ir.AttrInts{Value: v} }
func testString(v string) ir.AttrValue       { return ir.AttrString{Value: v} }
func testGraphAttr(g *ir.Graph) ir.AttrValue { return &ir.AttrGraph{Value: g} }

func hasCode(issues []analysis.OpsetIssue, code string) bool {
	for _, issue := range issues {
		if issue.Code == code {
			return true
		}
	}
	return false
}

func codes(issues []analysis.OpsetIssue) []string {
	out := make([]string, len(issues))
	for i, issue := range issues {
		out[i] = issue.Code
	}
	return out
}

func assertNoErrors(t *testing.T, report analysis.OpsetReport) {
	t.Helper()
	if len(report.Errors) != 0 {
		t.Fatalf("unexpected errors: %v", report.ErrorStrings())
	}
}

func assertErrorCode(t *testing.T, report analysis.OpsetReport, code string) {
	t.Helper()
	if !hasCode(report.Errors, code) {
		t.Fatalf("expected error %q, got errors=%v warnings=%v", code, codes(report.Errors), codes(report.Warnings))
	}
}

func assertWarningCode(t *testing.T, report analysis.OpsetReport, code string) {
	t.Helper()
	if !hasCode(report.Warnings, code) {
		t.Fatalf("expected warning %q, got errors=%v warnings=%v", code, codes(report.Errors), codes(report.Warnings))
	}
}

// ---- 策略 ----

// TestOpsetPolicyHelpers 固定策略默认值与选项语义。
func TestOpsetPolicyHelpers(t *testing.T) {
	d := analysis.DefaultOpsetPolicy()
	if !d.Enforce || d.MaxDefaultOpset != 0 || d.EnforceMaxOpset || !d.RequireDefaultOpsetImport ||
		!d.RequireNodeDomainOpsetImport || !d.CheckUnsupportedOps || !d.CheckNodeVersions || !d.CheckMinVersions || !d.CheckUsage {
		t.Fatalf("DefaultOpsetPolicy = %+v", d)
	}
	l := analysis.LenientOpsetPolicy()
	if l.Enforce || l.EnforceMaxOpset {
		t.Fatalf("LenientOpsetPolicy = %+v", l)
	}
	p := d.WithMaxDefaultOpset(18, true)
	if p.MaxDefaultOpset != 18 || !p.EnforceMaxOpset {
		t.Fatalf("WithMaxDefaultOpset(18,true) = %+v", p)
	}
	p = d.WithMaxDefaultOpset(18, false)
	if p.MaxDefaultOpset != 18 || p.EnforceMaxOpset {
		t.Fatalf("WithMaxDefaultOpset(18,false) = %+v", p)
	}
	p = d.WithMaxDefaultOpset(0, true)
	if p.MaxDefaultOpset != 0 || p.EnforceMaxOpset {
		t.Fatalf("WithMaxDefaultOpset(0,true) = %+v", p)
	}
	if p := d.WithEnforce(false); p.Enforce {
		t.Fatalf("WithEnforce(false) = %+v", p)
	}
}

// TestValidModelAccepted 验证常见合法模型（默认域、别名、自定义域）默认策略下无错误无警告。
func TestValidModelAccepted(t *testing.T) {
	g := testGraph(
		[]ir.OpsetImport{
			testOpset("ai.onnx", 18),
			testOpset("ai.onnx.ml", 3),
			testOpset("com.microsoft", 1),
		},
		testNode("add", "Add", "ai.onnx", 18, nil, "a", "b"),
		testNode("relu", "Relu", "", 18, nil, "add_out"),
		testNode("zip", "ZipMap", "ai.onnx.ml", 3, nil, "add_out"),
		testNode("attn", "Attention", "com.microsoft", 1, nil, "add_out"),
		testNode("attn_legacy", "Attention", "", 18, nil, "add_out"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertNoErrors(t, report)
	if len(report.Warnings) != 0 {
		t.Fatalf("unexpected warnings: %v", report.WarningStrings())
	}
}

// TestDefaultDomainAliasImport 验证 import domain 使用 "ai.onnx" 时等价于默认域。
func TestDefaultDomainAliasImport(t *testing.T) {
	g := testGraph([]ir.OpsetImport{testOpset("ai.onnx", 18)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
		testNode("relu", "Relu", "ai.onnx", 18, nil, "add_out"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertNoErrors(t, report)
}

// TestMissingDefaultImport 验证默认域缺失：严格策略为 error，宽松策略降级为 warning，
// 且可通过 RequireDefaultOpsetImport=false 关闭检查。
func TestMissingDefaultImport(t *testing.T) {
	g := testGraph([]ir.OpsetImport{testOpset("ai.onnx.ml", 3)},
		testNode("zip", "ZipMap", "ai.onnx.ml", 3, nil, "scores"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/missing-default-import")

	report = analysis.ValidateModelOpsets(g, analysis.LenientOpsetPolicy())
	if len(report.Errors) != 0 {
		t.Fatalf("lenient policy reported errors: %v", report.ErrorStrings())
	}
	assertWarningCode(t, report, "opset/missing-default-import")

	p := analysis.DefaultOpsetPolicy()
	p.RequireDefaultOpsetImport = false
	report = analysis.ValidateModelOpsets(g, p)
	assertNoErrors(t, report)
}

// TestDuplicateAndConflictingImports 验证重复导入：同版本仅 warning，版本冲突为 error。
func TestDuplicateAndConflictingImports(t *testing.T) {
	g := testGraph(
		[]ir.OpsetImport{testOpset("", 18), testOpset("", 18)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertNoErrors(t, report)
	assertWarningCode(t, report, "opset/duplicate-import")

	// "" 与 "ai.onnx" 归一化后同域同版本：仍只 warning。
	g = testGraph(
		[]ir.OpsetImport{testOpset("", 18), testOpset("ai.onnx", 18)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
	)
	report = analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertNoErrors(t, report)
	assertWarningCode(t, report, "opset/duplicate-import")

	// 同域不同版本：语义歧义，error。
	g = testGraph(
		[]ir.OpsetImport{testOpset("", 18), testOpset("ai.onnx", 13)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
	)
	report = analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/conflicting-import")

	g = testGraph(
		[]ir.OpsetImport{testOpset("", 18), testOpset("", 13)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
	)
	report = analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/conflicting-import")
}

// TestInvalidOpsetVersion 验证 version<=0 的导入为错误。
func TestInvalidOpsetVersion(t *testing.T) {
	for _, v := range []int64{0, -1, -7} {
		g := testGraph([]ir.OpsetImport{testOpset("", v)})
		report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
		assertErrorCode(t, report, "opset/invalid-version")
	}
}

// TestDomainMissingImport 验证节点使用未导入的自定义域。
func TestDomainMissingImport(t *testing.T) {
	g := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("zip", "ZipMap", "ai.onnx.ml", 3, nil, "scores"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/domain-missing-import")

	p := analysis.DefaultOpsetPolicy()
	p.RequireNodeDomainOpsetImport = false
	report = analysis.ValidateModelOpsets(g, p)
	assertNoErrors(t, report)
}

// TestUnsupportedDomainAndOp 验证未知域与未实现算子被明确拒绝（按域/算子去重）。
func TestUnsupportedDomainAndOp(t *testing.T) {
	g := testGraph(
		[]ir.OpsetImport{testOpset("", 18), testOpset("org.example", 1)},
		testNode("custom", "Foo", "org.example", 1, nil, "a"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/unsupported-domain")
	if len(report.Errors) != 1 {
		t.Fatalf("expected one unsupported-domain error, got %v", codes(report.Errors))
	}
	if !strings.Contains(report.ErrorStrings()[0], "org.example") {
		t.Fatalf("unsupported-domain message should mention domain: %v", report.ErrorStrings())
	}

	// 未支持算子：同类节点只报告一次。
	g = testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("opt1", "OptionalGetElement", "", 18, nil, "a"),
		testNode("opt2", "OptionalGetElement", "", 18, nil, "b"),
	)
	report = analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/unsupported-op")
	if n := len(report.Errors); n != 1 {
		t.Fatalf("duplicate unsupported-op errors = %d, want 1: %v", n, codes(report.Errors))
	}

	// 关闭 CheckUnsupportedOps 后不检查算子支持。
	p := analysis.DefaultOpsetPolicy()
	p.CheckUnsupportedOps = false
	report = analysis.ValidateModelOpsets(g, p)
	assertNoErrors(t, report)
}

// TestMinVersionRequirements 验证算子最低 opset（如 Gelu 需 20、Mish 需 18）以及
// 不默认拒绝 opset>18 的 Gelu 测试模型。
func TestMinVersionRequirements(t *testing.T) {
	// 低于算子引入版本：error。
	mish17 := testGraph([]ir.OpsetImport{testOpset("", 17)},
		testNode("mish", "Mish", "", 17, nil, "x"),
	)
	assertErrorCode(t, analysis.ValidateModelOpsets(mish17, analysis.DefaultOpsetPolicy()), "opset/op-version-too-low")

	gelu18 := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("gelu", "Gelu", "", 18, nil, "x"),
	)
	assertErrorCode(t, analysis.ValidateModelOpsets(gelu18, analysis.DefaultOpsetPolicy()), "opset/op-version-too-low")

	ln16 := testGraph([]ir.OpsetImport{testOpset("", 16)},
		testNode("ln", "LayerNormalization", "", 16, nil, "x", "s", "b"),
	)
	assertErrorCode(t, analysis.ValidateModelOpsets(ln16, analysis.DefaultOpsetPolicy()), "opset/op-version-too-low")

	bw17 := testGraph([]ir.OpsetImport{testOpset("", 17)},
		testNode("and", "BitwiseAnd", "", 17, nil, "a", "b"),
	)
	assertErrorCode(t, analysis.ValidateModelOpsets(bw17, analysis.DefaultOpsetPolicy()), "opset/op-version-too-low")

	ge10 := testGraph([]ir.OpsetImport{testOpset("", 10)},
		testNode("ge", "GatherElements", "", 10, nil, "x", "idx"),
	)
	assertErrorCode(t, analysis.ValidateModelOpsets(ge10, analysis.DefaultOpsetPolicy()), "opset/op-version-too-low")

	// 合法版本：Gelu(20) 默认策略不因 >18 被拒绝。
	gelu20 := testGraph([]ir.OpsetImport{testOpset("", 20)},
		testNode("gelu", "Gelu", "", 20, nil, "x"),
	)
	assertNoErrors(t, analysis.ValidateModelOpsets(gelu20, analysis.DefaultOpsetPolicy()))

	// 边界合法的例子：LayerNorm 17、Resize 10、Upsample 9（Upsample 最低版本为 1，不设限）。
	ln17 := testGraph([]ir.OpsetImport{testOpset("", 17)},
		testNode("ln", "LayerNormalization", "", 17, nil, "x", "s", "b"),
	)
	assertNoErrors(t, analysis.ValidateModelOpsets(ln17, analysis.DefaultOpsetPolicy()))

	resize10 := testGraph([]ir.OpsetImport{testOpset("", 10)},
		testNode("resize", "Resize", "", 10, nil, "x", "scales"),
	)
	assertNoErrors(t, analysis.ValidateModelOpsets(resize10, analysis.DefaultOpsetPolicy()))

	upsample9 := testGraph([]ir.OpsetImport{testOpset("", 9)},
		testNode("up", "Upsample", "", 9, nil, "x", "scales"),
	)
	assertNoErrors(t, analysis.ValidateModelOpsets(upsample9, analysis.DefaultOpsetPolicy()))
}

// TestMaxDefaultOpsetPolicy 验证最大 opset 上限是可选项：默认不限制；
// 设定上限时可按 fatal 开关决定 error 还是 warning。
func TestMaxDefaultOpsetPolicy(t *testing.T) {
	g := testGraph([]ir.OpsetImport{testOpset("", 20)},
		testNode("gelu", "Gelu", "", 20, nil, "x"),
	)

	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertNoErrors(t, report)
	if len(report.Warnings) != 0 {
		t.Fatalf("default policy should not warn about opset 20: %v", report.WarningStrings())
	}

	p := analysis.DefaultOpsetPolicy().WithMaxDefaultOpset(18, false)
	report = analysis.ValidateModelOpsets(g, p)
	assertNoErrors(t, report)
	assertWarningCode(t, report, "opset/max-opset-exceeded")

	p = analysis.DefaultOpsetPolicy().WithMaxDefaultOpset(18, true)
	report = analysis.ValidateModelOpsets(g, p)
	assertErrorCode(t, report, "opset/max-opset-exceeded")

	// 宽松策略下即使 fatal=true 也降级为 warning。
	p = analysis.LenientOpsetPolicy().WithMaxDefaultOpset(18, true)
	report = analysis.ValidateModelOpsets(g, p)
	if len(report.Errors) != 0 {
		t.Fatalf("lenient max-opset errors: %v", codes(report.Errors))
	}
	assertWarningCode(t, report, "opset/max-opset-exceeded")

	// 上限等于声明版本：不触发。
	p = analysis.DefaultOpsetPolicy().WithMaxDefaultOpset(20, true)
	report = analysis.ValidateModelOpsets(g, p)
	assertNoErrors(t, report)
}

// TestNodeVersionChecks 验证节点版本缺失/与导入不一致会被报错，且可关闭。
func TestNodeVersionChecks(t *testing.T) {
	zero := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("add0", "Add", "", 0, nil, "a", "b"),
	)
	mismatch := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("add13", "Add", "", 13, nil, "a", "b"),
	)
	for _, tc := range []struct {
		name string
		g    *ir.Graph
		code string
	}{
		{"missing", zero, "opset/node-version-missing"},
		{"mismatch", mismatch, "opset/node-version-mismatch"},
	} {
		report := analysis.ValidateModelOpsets(tc.g, analysis.DefaultOpsetPolicy())
		assertErrorCode(t, report, tc.code)

		p := analysis.DefaultOpsetPolicy()
		p.CheckNodeVersions = false
		report = analysis.ValidateModelOpsets(tc.g, p)
		assertNoErrors(t, report)
	}
}

// TestUsageConflicts 覆盖 opset 18 相关的属性/输入形态矛盾（error）与未实现语义（warning）。
func TestUsageConflicts(t *testing.T) {
	type tc struct {
		name     string
		op       string
		version  int64
		attrs    map[string]ir.AttrValue
		inputs   []string
		nOut     int
		wantErr  string
		wantWarn string
	}
	base := func(op string, version int64, attrs map[string]ir.AttrValue, inputs ...string) tc {
		return tc{name: fmt.Sprintf("%s_v%d", op, version), op: op, version: version, attrs: attrs, inputs: inputs, nOut: 1}
	}
	cases := []tc{
		// 合法写法（不应报错/警告）。
		base("ReduceMax", 17, map[string]ir.AttrValue{"axes": testInts(1)}, "x"),
		base("ReduceSum", 12, map[string]ir.AttrValue{"axes": testInts(1)}, "x"),
		base("Squeeze", 12, map[string]ir.AttrValue{"axes": testInts(1)}, "x"),
		base("Pad", 10, map[string]ir.AttrValue{"pads": testInts(1, 1)}, "x"),
		base("Slice", 9, map[string]ir.AttrValue{"starts": testInts(0), "ends": testInts(1)}, "x"),
		base("Split", 11, map[string]ir.AttrValue{"split": testInts(2, 2)}, "x"),
		base("Split", 13, nil, "x", "split"),
		{name: "Split18_num_outputs", op: "Split", version: 18, attrs: map[string]ir.AttrValue{"num_outputs": testInt(2)}, inputs: []string{"x"}, nOut: 2},
		{name: "ScatterElements18_reduction_add", op: "ScatterElements", version: 18, attrs: map[string]ir.AttrValue{"reduction": testString("add")}, inputs: []string{"d", "i", "u"}, nOut: 1},
		{name: "ScatterElements18_reduction_max", op: "ScatterElements", version: 18, attrs: map[string]ir.AttrValue{"reduction": testString("max")}, inputs: []string{"d", "i", "u"}, nOut: 1},
		{name: "ScatterND18_reduction_add", op: "ScatterND", version: 18, attrs: map[string]ir.AttrValue{"reduction": testString("add")}, inputs: []string{"d", "i", "u"}, nOut: 1},
		{name: "ConvTranspose18_auto_pad_same_upper", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"auto_pad": testString("SAME_UPPER")}, inputs: []string{"x", "w"}, nOut: 1},
		{name: "ConvTranspose11_auto_pad_same_lower", op: "ConvTranspose", version: 11, attrs: map[string]ir.AttrValue{"auto_pad": testString("SAME_LOWER")}, inputs: []string{"x", "w"}, nOut: 1},
		{name: "ConvTranspose18_auto_pad_notset_pads", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"auto_pad": testString("NOTSET"), "pads": testInts(1, 1, 1, 1)}, inputs: []string{"x", "w"}, nOut: 1},
		{name: "ConvTranspose18_output_shape", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"output_shape": testInts(4, 4)}, inputs: []string{"x", "w"}, nOut: 1},
		{name: "GroupNormalization18", op: "GroupNormalization", version: 18, attrs: map[string]ir.AttrValue{"num_groups": testInt(2)}, inputs: []string{"x", "scale", "bias"}, nOut: 1},
		{name: "GroupNormalization21_stash1", op: "GroupNormalization", version: 21, attrs: map[string]ir.AttrValue{"num_groups": testInt(2), "stash_type": testInt(1)}, inputs: []string{"x", "scale", "bias"}, nOut: 1},
		base("Resize", 10, nil, "x", "scales"),
		base("Reshape", 14, map[string]ir.AttrValue{"allowzero": testInt(0)}, "x", "shape"),
		base("Clip", 10, map[string]ir.AttrValue{"min": testInt(0)}, "x"),
		base("TopK", 9, map[string]ir.AttrValue{"k": testInt(2)}, "x"),
		base("Softmax", 13, nil, "x"),
		base("Softmax", 11, map[string]ir.AttrValue{"axis": testInt(1)}, "x"),
		// 已实现的 opset 18/14/17 语义：合法用法不再产生 warning。
		{name: "Pad18_axes_input", op: "Pad", version: 18, inputs: []string{"x", "pads", "val", "axes"}, nOut: 1},
		{name: "Reshape14_allowzero1", op: "Reshape", version: 14, attrs: map[string]ir.AttrValue{"allowzero": testInt(1)}, inputs: []string{"x", "shape"}, nOut: 1},
		{name: "LayerNorm18_multi_output", op: "LayerNormalization", version: 18, inputs: []string{"x", "scale", "bias"}, nOut: 3},
		{name: "ReduceSum18_noop", op: "ReduceSum", version: 18, attrs: map[string]ir.AttrValue{"noop_with_empty_axes": testInt(1)}, inputs: []string{"x", "axes"}, nOut: 1},
		{name: "ReduceMax18_noop", op: "ReduceMax", version: 18, attrs: map[string]ir.AttrValue{"noop_with_empty_axes": testInt(1)}, inputs: []string{"x", "axes"}, nOut: 1},
		// Resize-18 已实现：axes/antialias/keep_aspect_ratio_policy 不再 warning。
		{name: "Resize18_axes_attr", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"axes": testInts(2, 3)}, inputs: []string{"x", "", "scales", "sizes"}, nOut: 1},
		{name: "Resize18_antialias_linear", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"mode": testString("linear"), "antialias": testInt(1)}, inputs: []string{"x", "", "scales"}, nOut: 1},
		{name: "Resize18_keep_aspect_not_larger", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"keep_aspect_ratio_policy": testString("not_larger")}, inputs: []string{"x", "", "sizes"}, nOut: 1},
		{name: "Resize18_exclude_outside", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"exclude_outside": testInt(1)}, inputs: []string{"x", "", "scales"}, nOut: 1},
		{name: "Resize18_tf_crop_and_resize", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"coordinate_transformation_mode": testString("tf_crop_and_resize")}, inputs: []string{"x", "roi", "", "sizes"}, nOut: 1},
		{name: "Resize19_half_pixel_symmetric", op: "Resize", version: 19, attrs: map[string]ir.AttrValue{"coordinate_transformation_mode": testString("half_pixel_symmetric")}, inputs: []string{"x", "", "scales"}, nOut: 1},

		// 属性/输入迁移矛盾：error。
		{name: "ReduceMax18_axes_attr", op: "ReduceMax", version: 18, attrs: map[string]ir.AttrValue{"axes": testInts(1)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ReduceSum13_axes_attr", op: "ReduceSum", version: 13, attrs: map[string]ir.AttrValue{"axes": testInts(1)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ReduceMax17_axes_input", op: "ReduceMax", version: 17, inputs: []string{"x", "axes"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ReduceSum12_axes_input", op: "ReduceSum", version: 12, inputs: []string{"x", "axes"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Squeeze13_axes_attr", op: "Squeeze", version: 13, attrs: map[string]ir.AttrValue{"axes": testInts(1)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Unsqueeze12_axes_input", op: "Unsqueeze", version: 12, inputs: []string{"x", "axes"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Pad11_pads_attr", op: "Pad", version: 11, attrs: map[string]ir.AttrValue{"pads": testInts(1, 1)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Pad18_value_attr", op: "Pad", version: 18, attrs: map[string]ir.AttrValue{"value": testInt(0)}, inputs: []string{"x", "pads"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Pad10_pads_input", op: "Pad", version: 10, inputs: []string{"x", "pads"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Pad17_four_inputs", op: "Pad", version: 17, inputs: []string{"x", "pads", "val", "axes"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Slice18_starts_attr", op: "Slice", version: 18, attrs: map[string]ir.AttrValue{"starts": testInts(0)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Slice9_starts_input", op: "Slice", version: 9, inputs: []string{"x", "starts", "ends"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Split18_split_attr", op: "Split", version: 18, attrs: map[string]ir.AttrValue{"split": testInts(2, 2)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Split18_split_and_num_outputs", op: "Split", version: 18, attrs: map[string]ir.AttrValue{"num_outputs": testInt(2)}, inputs: []string{"x", "split"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Split18_num_outputs_mismatch", op: "Split", version: 18, attrs: map[string]ir.AttrValue{"num_outputs": testInt(3)}, inputs: []string{"x"}, nOut: 2, wantErr: "opset/usage-conflict"},
		{name: "Split18_num_outputs_zero", op: "Split", version: 18, attrs: map[string]ir.AttrValue{"num_outputs": testInt(0)}, inputs: []string{"x"}, nOut: 2, wantErr: "opset/usage-conflict"},
		{name: "ScatterElements13_reduction_attr", op: "ScatterElements", version: 13, attrs: map[string]ir.AttrValue{"reduction": testString("add")}, inputs: []string{"d", "i", "u"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ScatterElements17_reduction_max", op: "ScatterElements", version: 17, attrs: map[string]ir.AttrValue{"reduction": testString("max")}, inputs: []string{"d", "i", "u"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ScatterElements18_reduction_invalid", op: "ScatterElements", version: 18, attrs: map[string]ir.AttrValue{"reduction": testString("bogus")}, inputs: []string{"d", "i", "u"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ScatterND15_reduction_attr", op: "ScatterND", version: 15, attrs: map[string]ir.AttrValue{"reduction": testString("add")}, inputs: []string{"d", "i", "u"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ScatterND17_reduction_max", op: "ScatterND", version: 17, attrs: map[string]ir.AttrValue{"reduction": testString("max")}, inputs: []string{"d", "i", "u"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_invalid_auto_pad", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"auto_pad": testString("BOGUS")}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_auto_pad_with_pads", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"auto_pad": testString("SAME_UPPER"), "pads": testInts(0, 0, 0, 0)}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_valid_auto_pad_with_pads", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"auto_pad": testString("VALID"), "pads": testInts(0, 0, 0, 0)}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_output_shape_nonpositive", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"output_shape": testInts(0, 4)}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_output_shape_empty", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"output_shape": testInts()}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "ConvTranspose18_output_shape_with_valid_auto_pad", op: "ConvTranspose", version: 18, attrs: map[string]ir.AttrValue{"output_shape": testInts(4, 4), "auto_pad": testString("VALID")}, inputs: []string{"x", "w"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "GroupNormalization18_stash_type", op: "GroupNormalization", version: 18, attrs: map[string]ir.AttrValue{"num_groups": testInt(2), "stash_type": testInt(1)}, inputs: []string{"x", "scale", "bias"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Split17_num_outputs", op: "Split", version: 17, attrs: map[string]ir.AttrValue{"num_outputs": testInt(2)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Split11_split_input", op: "Split", version: 11, inputs: []string{"x", "split"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Resize10_coord_attr", op: "Resize", version: 10, attrs: map[string]ir.AttrValue{"coordinate_transformation_mode": testString("half_pixel")}, inputs: []string{"x", "scales"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Resize10_roi_input", op: "Resize", version: 10, inputs: []string{"x", "roi", "scales"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Resize17_axes_attr", op: "Resize", version: 17, attrs: map[string]ir.AttrValue{"axes": testInts(2, 3)}, inputs: []string{"x", "", "scales", "sizes"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Resize18_half_pixel_symmetric", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"coordinate_transformation_mode": testString("half_pixel_symmetric")}, inputs: []string{"x", "", "scales"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Reshape13_allowzero", op: "Reshape", version: 13, attrs: map[string]ir.AttrValue{"allowzero": testInt(0)}, inputs: []string{"x", "shape"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Clip18_min_attr", op: "Clip", version: 18, attrs: map[string]ir.AttrValue{"min": testInt(0)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "Clip10_min_input", op: "Clip", version: 10, inputs: []string{"x", "min"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "TopK18_k_attr", op: "TopK", version: 18, attrs: map[string]ir.AttrValue{"k": testInt(2)}, inputs: []string{"x"}, nOut: 1, wantErr: "opset/usage-conflict"},
		{name: "TopK9_k_input", op: "TopK", version: 9, inputs: []string{"x", "k"}, nOut: 1, wantErr: "opset/usage-conflict"},

		// 合法但当前实现未覆盖/运行时会显式报错的组合：warning（不是 error）。
		{name: "Resize18_nearest_antialias", op: "Resize", version: 18, attrs: map[string]ir.AttrValue{"mode": testString("nearest"), "antialias": testInt(1)}, inputs: []string{"x", "", "scales"}, nOut: 1, wantWarn: "opset/unsupported-semantics"},
		{name: "Softmax11_default_axis", op: "Softmax", version: 11, inputs: []string{"x"}, nOut: 1, wantWarn: "opset/legacy-softmax-default"},
		{name: "GroupNormalization21_stash10", op: "GroupNormalization", version: 21, attrs: map[string]ir.AttrValue{"num_groups": testInt(2), "stash_type": testInt(10)}, inputs: []string{"x", "scale", "bias"}, nOut: 1, wantWarn: "opset/unsupported-semantics"},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			attrs := c.attrs
			node := testNodeOutputs(c.name, c.op, "", c.version, attrs, c.nOut, c.inputs...)
			g := testGraph([]ir.OpsetImport{testOpset("", c.version)}, node)
			report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
			switch {
			case c.wantErr != "":
				assertErrorCode(t, report, c.wantErr)
				if c.wantWarn != "" && !hasCode(report.Warnings, c.wantWarn) {
					t.Fatalf("expected warning %q, got %v", c.wantWarn, codes(report.Warnings))
				}
			case c.wantWarn != "":
				if len(report.Errors) != 0 {
					t.Fatalf("unexpected errors: %v", report.ErrorStrings())
				}
				assertWarningCode(t, report, c.wantWarn)
			default:
				assertNoErrors(t, report)
				if len(report.Warnings) != 0 {
					t.Fatalf("unexpected warnings: %v", report.WarningStrings())
				}
			}
		})
	}
}

// TestSubgraphValidation 验证 If/Loop 等子图内部的节点同样参与 opset 校验，
// 且子图节点继承的版本来自模型 opset_import。
func TestSubgraphValidation(t *testing.T) {
	thenG := &ir.Graph{Nodes: []*ir.Node{
		testNode("sub_reduce", "ReduceMax", "", 18, map[string]ir.AttrValue{"axes": testInts(1)}, "x"),
		testNode("sub_old", "Relu", "", 13, nil, "x"),
		testNode("sub_ok", "Relu", "", 18, nil, "x"),
	}}
	elseG := &ir.Graph{Nodes: []*ir.Node{
		testNode("sub_bad", "ConvInteger", "", 18, nil, "x"),
	}}
	ifNode := testNode("if", "If", "", 18, map[string]ir.AttrValue{
		"then_branch": testGraphAttr(thenG),
		"else_branch": testGraphAttr(elseG),
	}, "cond")
	g := testGraph([]ir.OpsetImport{testOpset("", 18)}, ifNode)

	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/usage-conflict")
	assertErrorCode(t, report, "opset/node-version-mismatch")
	assertErrorCode(t, report, "opset/unsupported-op")

	wantNode := map[string]bool{"sub_reduce": false, "sub_old": false, "sub_bad": false}
	for _, issue := range report.Errors {
		if _, ok := wantNode[issue.Node]; ok {
			wantNode[issue.Node] = true
		}
	}
	for name, found := range wantNode {
		if !found {
			t.Fatalf("expected an error for subgraph node %q, got %v", name, report.ErrorStrings())
		}
	}
	// 子图内合法节点不应报错。
	for _, issue := range report.Errors {
		if issue.Node == "sub_ok" {
			t.Fatalf("sub_ok should be valid, got %v", issue.String())
		}
	}
}

// TestLenientCompatibilityAPI 验证旧接口不会返回致命错误，只给出 warning 字符串。
func TestLenientCompatibilityAPI(t *testing.T) {
	valid := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("add", "Add", "", 18, nil, "a", "b"),
	)
	if warns := analysis.ValidateOpsetCompatibility(valid); len(warns) != 0 {
		t.Fatalf("valid model warnings = %v, want none", warns)
	}

	bad := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("rm", "ReduceMax", "", 18, map[string]ir.AttrValue{"axes": testInts(1)}, "x"),
	)
	warns := analysis.ValidateOpsetCompatibility(bad)
	if len(warns) == 0 {
		t.Fatal("expected legacy compatibility warnings for usage conflict")
	}
	if !strings.Contains(warns[0], "opset/usage-conflict") {
		t.Fatalf("legacy warnings = %v, want opset/usage-conflict", warns)
	}

	unsupported := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("c", "ConvInteger", "", 18, nil, "x"),
	)
	warns = analysis.ValidateOpsetCompatibility(unsupported)
	if len(warns) == 0 || !strings.Contains(strings.Join(warns, "\n"), "opset/unsupported-op") {
		t.Fatalf("legacy warnings = %v, want opset/unsupported-op", warns)
	}

	// 宽松策略下致命问题也全部进入 Warnings。
	report := analysis.ValidateModelOpsets(bad, analysis.LenientOpsetPolicy())
	if len(report.Errors) != 0 {
		t.Fatalf("lenient errors = %v", report.ErrorStrings())
	}
	if !hasCode(report.Warnings, "opset/usage-conflict") {
		t.Fatalf("lenient warnings = %v", codes(report.Warnings))
	}
}

// TestReportErrorFormatting 验证 Err()/ErrorStrings/WarningStrings 的聚合与 nil 行为。
func TestReportErrorFormatting(t *testing.T) {
	g := testGraph([]ir.OpsetImport{testOpset("", 17)},
		testNode("mish", "Mish", "", 17, nil, "x"),
	)
	report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
	err := report.Err()
	if err == nil {
		t.Fatal("expected Err() non-nil")
	}
	msg := err.Error()
	if !strings.Contains(msg, "opset/op-version-too-low") || !strings.Contains(msg, "mish") {
		t.Fatalf("Err() = %q, want code and node name", msg)
	}
	if len(report.ErrorStrings()) != 1 || len(report.WarningStrings()) != 0 {
		t.Fatalf("strings: errors=%v warnings=%v", report.ErrorStrings(), report.WarningStrings())
	}

	ok := testGraph([]ir.OpsetImport{testOpset("", 18)},
		testNode("relu", "Relu", "", 18, nil, "x"),
	)
	if err := analysis.ValidateModelOpsets(ok, analysis.DefaultOpsetPolicy()).Err(); err != nil {
		t.Fatalf("valid Err() = %v, want nil", err)
	}

	// nil 图：严格为 error，宽松为 warning。
	report = analysis.ValidateModelOpsets(nil, analysis.DefaultOpsetPolicy())
	assertErrorCode(t, report, "opset/nil-graph")
	if report.Err() == nil {
		t.Fatal("Err() for nil graph should be non-nil")
	}
	report = analysis.ValidateModelOpsets(nil, analysis.LenientOpsetPolicy())
	if len(report.Errors) != 0 {
		t.Fatalf("lenient nil graph errors = %v", report.ErrorStrings())
	}
	assertWarningCode(t, report, "opset/nil-graph")
}

// TestIssueStringFormat 验证单条诊断的文本包含 code/node/op/opset 便于定位。
func TestIssueStringFormat(t *testing.T) {
	issue := analysis.OpsetIssue{
		Code:    "opset/usage-conflict",
		Node:    "n1",
		Domain:  "com.microsoft",
		OpType:  "Attention",
		Opset:   1,
		Message: "detail",
	}
	s := issue.String()
	for _, want := range []string{"opset/usage-conflict", "n1", "com.microsoft::Attention", "[opset 1]", "detail"} {
		if !strings.Contains(s, want) {
			t.Errorf("OpsetIssue.String() = %q, missing %q", s, want)
		}
	}
}
