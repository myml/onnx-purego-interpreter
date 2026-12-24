package ops

import (
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// opset18Int / opset18String / opset18Node 是本文件内构造测试节点与属性的小工具。
func opset18Int(v int64) ir.AttrValue     { return ir.AttrInt{Value: v} }
func opset18String(v string) ir.AttrValue { return ir.AttrString{Value: v} }

func opset18Node(op string, version int64, attrs map[string]ir.AttrValue, nOut int) *ir.Node {
	if attrs == nil {
		attrs = map[string]ir.AttrValue{}
	}
	outs := make([]string, nOut)
	for i := range outs {
		outs[i] = fmt.Sprintf("%s_out%d", op, i)
	}
	return &ir.Node{OpType: op, OpsetVersion: version, Attrs: attrs, Outputs: outs}
}

func opset18FloatTensor(shape tensor.Shape, data ...float32) *tensor.Dense[float32] {
	return tensor.NewDense[float32](shape, data)
}

func opset18Int64Tensor(v ...int64) *tensor.Dense[int64] {
	return tensor.NewDense[int64](tensor.Shape{len(v)}, v)
}

func opset18Lookup(t *testing.T, name string) OpFunc {
	t.Helper()
	reg := NewRegistry()
	RegisterAll(reg)
	fn := reg.Lookup(name)
	if fn == nil {
		t.Fatalf("op %q is not registered", name)
	}
	return fn
}

func opset18ConcatFloat(outs []tensor.Tensor) []float32 {
	var all []float32
	for _, o := range outs {
		all = append(all, o.(*tensor.Dense[float32]).Data()...)
	}
	return all
}

// ---- Pad-18 axes ----

// TestPadAxesOpset18 验证 Pad-18 的 axes 输入：支持单轴/多轴、负轴、任意轴顺序、
// 非零 constant_value，并拒绝越界/重复轴与 pads 长度不匹配。
func TestPadAxesOpset18(t *testing.T) {
	newX := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6)
	}
	scalar := func(v float32) *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{}, v)
	}
	padNode := func(version int64, mode string) *ir.Node {
		return opset18Node("Pad", version, map[string]ir.AttrValue{"mode": opset18String(mode)}, 1)
	}

	t.Run("single_axis_negative_axis", func(t *testing.T) {
		// axes=[-1] → axis 1；pads=[1,2] 只作用于列。
		out, err := opPad(padNode(18, "constant"), []tensor.Tensor{
			newX(),
			opset18Int64Tensor(1, 2),
			scalar(0),
			opset18Int64Tensor(-1),
		})
		if err != nil {
			t.Fatalf("opPad: %v", err)
		}
		want := []float32{0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0}
		if !out[0].Shape().Equal(tensor.Shape{2, 6}) {
			t.Fatalf("shape = %v, want [2 6]", out[0].Shape())
		}
		assertClose(t, "Pad axes=[-1]", out[0].(*tensor.Dense[float32]).Data(), want, 1e-6)
	})

	t.Run("multi_axis_unsorted", func(t *testing.T) {
		// axes=[1,0]，pads=[0,1,1,0] 对应 axis1(begin0,end1)、axis0(begin1,end0)。
		out, err := opPad(padNode(18, "constant"), []tensor.Tensor{
			newX(),
			opset18Int64Tensor(0, 1, 1, 0),
			scalar(0),
			opset18Int64Tensor(1, 0),
		})
		if err != nil {
			t.Fatalf("opPad: %v", err)
		}
		want := []float32{0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0}
		if !out[0].Shape().Equal(tensor.Shape{3, 4}) {
			t.Fatalf("shape = %v, want [3 4]", out[0].Shape())
		}
		assertClose(t, "Pad axes=[1,0]", out[0].(*tensor.Dense[float32]).Data(), want, 1e-6)
	})

	t.Run("nonzero_constant_value", func(t *testing.T) {
		out, err := opPad(padNode(18, "constant"), []tensor.Tensor{
			newX(),
			opset18Int64Tensor(1, 1),
			scalar(9),
			opset18Int64Tensor(1),
		})
		if err != nil {
			t.Fatalf("opPad: %v", err)
		}
		want := []float32{9, 1, 2, 3, 9, 9, 4, 5, 6, 9}
		if !out[0].Shape().Equal(tensor.Shape{2, 5}) {
			t.Fatalf("shape = %v, want [2 5]", out[0].Shape())
		}
		assertClose(t, "Pad axes=[1] const=9", out[0].(*tensor.Dense[float32]).Data(), want, 1e-6)
	})

	t.Run("invalid_axes_and_pads", func(t *testing.T) {
		bad := []struct {
			name  string
			pads  []int64
			axes  []int64
			value float32
		}{
			{"axis_out_of_range", []int64{1, 1}, []int64{2}, 0},
			{"duplicate_axis", []int64{1, 1, 1, 1}, []int64{1, 1}, 0},
			{"pads_length_mismatch", []int64{1, 1, 1}, []int64{1}, 0},
		}
		for _, tc := range bad {
			t.Run(tc.name, func(t *testing.T) {
				_, err := opPad(padNode(18, "constant"), []tensor.Tensor{
					newX(),
					opset18Int64Tensor(tc.pads...),
					scalar(tc.value),
					opset18Int64Tensor(tc.axes...),
				})
				if err == nil {
					t.Fatal("expected error, got nil")
				}
			})
		}
	})
}

// TestPadAxesVersionBoundary 验证 Pad-18 axes 仅在新版本生效：
// opset 17 即使有第 4 个输入也按旧语义（忽略 axes，pads 为完整 2*rank）；
// opset 18 与未知版本（-1）按 axes 映射。
func TestPadAxesVersionBoundary(t *testing.T) {
	newX := func() *tensor.Dense[float32] {
		return opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6)
	}
	zero := opset18FloatTensor(tensor.Shape{}, 0)
	run := func(version int64, pads, axes []int64) (tensor.Tensor, error) {
		node := opset18Node("Pad", version, map[string]ir.AttrValue{"mode": opset18String("constant")}, 1)
		out, err := opPad(node, []tensor.Tensor{
			newX(),
			opset18Int64Tensor(pads...),
			zero,
			opset18Int64Tensor(axes...),
		})
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}

	// v17：旧语义忽略 axes，pads 完整作用于 [row, col]。
	oldOut, err := run(17, []int64{1, 0, 0, 1}, []int64{0})
	if err != nil {
		t.Fatalf("Pad v17: %v", err)
	}
	if !oldOut.Shape().Equal(tensor.Shape{3, 4}) {
		t.Fatalf("Pad v17 shape = %v, want [3 4] (old full-pads semantics)", oldOut.Shape())
	}
	assertClose(t, "Pad v17 old semantics", oldOut.(*tensor.Dense[float32]).Data(),
		[]float32{0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0}, 1e-6)

	// v18：axes=[0] + pads=[1,1] 只给第 0 维首尾各 pad 1。
	newOut, err := run(18, []int64{1, 1}, []int64{0})
	if err != nil {
		t.Fatalf("Pad v18: %v", err)
	}
	if !newOut.Shape().Equal(tensor.Shape{4, 3}) {
		t.Fatalf("Pad v18 shape = %v, want [4 3]", newOut.Shape())
	}
	wantNew := []float32{0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0}
	assertClose(t, "Pad v18 axes semantics", newOut.(*tensor.Dense[float32]).Data(), wantNew, 1e-6)

	// 未知版本 -1：按 axes 存在处理（不猜成旧版本）。
	unknownOut, err := run(-1, []int64{1, 1}, []int64{0})
	if err != nil {
		t.Fatalf("Pad version=-1: %v", err)
	}
	if !unknownOut.Shape().Equal(tensor.Shape{4, 3}) {
		t.Fatalf("Pad version=-1 shape = %v, want [4 3]", unknownOut.Shape())
	}
	assertClose(t, "Pad version=-1 axes semantics", unknownOut.(*tensor.Dense[float32]).Data(), wantNew, 1e-6)
}

// ---- Reduce-18 noop_with_empty_axes 与 axes 优先级 ----

// TestReduceNoopWithEmptyAxes 验证所有 Reduce 算子在 opset 18 下：
// noop_with_empty_axes=1 + 空 axes → 原样返回输入；noop=0 + 空 axes → 全轴归约；
// 非空 axes 时 noop=1 不阻止归约。
func TestReduceNoopWithEmptyAxes(t *testing.T) {
	allOps := []string{
		"ReduceMax", "ReduceMin", "ReduceSum", "ReduceMean", "ReduceProd",
		"ReduceSumSquare", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
	}
	emptyAxes := func() *tensor.Dense[int64] { return tensor.NewDense[int64](tensor.Shape{0}, nil) }
	newX := func() *tensor.Dense[float32] { return opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6) }

	for _, name := range allOps {
		fn := opset18Lookup(t, name)
		t.Run(name+"/noop_empty_identity", func(t *testing.T) {
			node := opset18Node(name, 18, map[string]ir.AttrValue{"noop_with_empty_axes": opset18Int(1)}, 1)
			x := newX()
			out, err := fn(node, []tensor.Tensor{x, emptyAxes()})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if len(out) != 1 {
				t.Fatalf("outputs = %d, want 1", len(out))
			}
			got := out[0].(*tensor.Dense[float32])
			if !got.Shape().Equal(x.Shape()) || !reflect.DeepEqual(got.Data(), x.Data()) {
				t.Fatalf("%s noop identity: got shape=%v data=%v, want shape=%v data=%v", name, got.Shape(), got.Data(), x.Shape(), x.Data())
			}
		})
		t.Run(name+"/empty_axes_reduce_all", func(t *testing.T) {
			node := opset18Node(name, 18, map[string]ir.AttrValue{"noop_with_empty_axes": opset18Int(0)}, 1)
			x := newX()
			out, err := fn(node, []tensor.Tensor{x, emptyAxes()})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if len(out) != 1 || out[0].Len() != 1 {
				t.Fatalf("%s noop=0 empty axes: got %d outputs, len=%d; want single scalar", name, len(out), out[0].Len())
			}
		})
	}

	// 非空 axes 时 noop_with_empty_axes=1 仍正常归约。
	{
		fn := opset18Lookup(t, "ReduceMax")
		node := opset18Node("ReduceMax", 18, map[string]ir.AttrValue{"noop_with_empty_axes": opset18Int(1)}, 1)
		out, err := fn(node, []tensor.Tensor{newX(), opset18Int64Tensor(0)})
		if err != nil {
			t.Fatalf("ReduceMax noop with axes: %v", err)
		}
		assertClose(t, "ReduceMax noop non-empty axes", out[0].(*tensor.Dense[float32]).Data(), []float32{4, 5, 6}, 1e-6)
	}
	{
		fn := opset18Lookup(t, "ReduceSum")
		node := opset18Node("ReduceSum", 18, map[string]ir.AttrValue{"noop_with_empty_axes": opset18Int(1)}, 1)
		out, err := fn(node, []tensor.Tensor{newX(), opset18Int64Tensor(0)})
		if err != nil {
			t.Fatalf("ReduceSum noop with axes: %v", err)
		}
		assertClose(t, "ReduceSum noop non-empty axes", out[0].(*tensor.Dense[float32]).Data(), []float32{5, 7, 9}, 1e-6)
	}
}

// TestReduceNoopVersionBoundary 验证 noop_with_empty_axes 的版本门槛：
// ReduceSum 自 13、其他 Reduce 自 18；更早版本忽略该属性（按空 axes 全轴归约），
// 未知版本（-1/0）按属性存在处理。
func TestReduceNoopVersionBoundary(t *testing.T) {
	emptyAxes := func() *tensor.Dense[int64] { return tensor.NewDense[int64](tensor.Shape{0}, nil) }
	newX := func() *tensor.Dense[float32] { return opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6) }
	cases := []struct {
		name     string
		op       string
		version  int64
		identity bool // true = 期望原样返回；false = 期望全轴归约成 1 个元素
	}{
		{"ReduceMax_v17_ignores_noop", "ReduceMax", 17, false},
		{"ReduceMax_v18_honors_noop", "ReduceMax", 18, true},
		{"ReduceMax_vneg1_honors_noop", "ReduceMax", -1, true},
		{"ReduceMax_v0_honors_noop", "ReduceMax", 0, true},
		{"ReduceSum_v12_ignores_noop", "ReduceSum", 12, false},
		{"ReduceSum_v13_honors_noop", "ReduceSum", 13, true},
		{"ReduceSum_vneg1_honors_noop", "ReduceSum", -1, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fn := opset18Lookup(t, tc.op)
			node := opset18Node(tc.op, tc.version, map[string]ir.AttrValue{"noop_with_empty_axes": opset18Int(1)}, 1)
			x := newX()
			out, err := fn(node, []tensor.Tensor{x, emptyAxes()})
			if err != nil {
				t.Fatalf("%s v%d: %v", tc.op, tc.version, err)
			}
			got := out[0].(*tensor.Dense[float32])
			if tc.identity {
				if !got.Shape().Equal(x.Shape()) || !reflect.DeepEqual(got.Data(), x.Data()) {
					t.Fatalf("%s v%d: expected identity, got shape=%v data=%v", tc.op, tc.version, got.Shape(), got.Data())
				}
			} else if got.Len() != 1 {
				t.Fatalf("%s v%d: expected full reduction (1 element), got shape=%v data=%v", tc.op, tc.version, got.Shape(), got.Data())
			}
		})
	}
}

// TestReduceAxesPrecedenceAndUnknownVersion 验证 axes 来源优先级：
// ReduceSum 阈值 13，其他 Reduce 阈值 18；旧版本属性优先，未知版本（-1/0）属性优先、
// 不再把 0 猜成 opset 18；单边提供时输入回退仍可用。
func TestReduceAxesPrecedenceAndUnknownVersion(t *testing.T) {
	newX := func() *tensor.Dense[float32] { return opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6) }
	// 同时提供 attr axes=[0] 与 input axes=[1]，用结果区分优先级。
	cases := []struct {
		name      string
		op        string
		version   int64
		wantShape tensor.Shape
		wantData  []float32
	}{
		{"ReduceMax_v18_input_wins", "ReduceMax", 18, tensor.Shape{2, 1}, []float32{3, 6}},
		{"ReduceMax_v17_attr_wins", "ReduceMax", 17, tensor.Shape{1, 3}, []float32{4, 5, 6}},
		{"ReduceMax_v0_attr_wins", "ReduceMax", 0, tensor.Shape{1, 3}, []float32{4, 5, 6}},
		{"ReduceMax_vneg1_attr_wins", "ReduceMax", -1, tensor.Shape{1, 3}, []float32{4, 5, 6}},
		{"ReduceSum_v13_input_wins", "ReduceSum", 13, tensor.Shape{2, 1}, []float32{6, 15}},
		{"ReduceSum_v12_attr_wins", "ReduceSum", 12, tensor.Shape{1, 3}, []float32{5, 7, 9}},
		{"ReduceSum_vneg1_attr_wins", "ReduceSum", -1, tensor.Shape{1, 3}, []float32{5, 7, 9}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fn := opset18Lookup(t, tc.op)
			node := opset18Node(tc.op, tc.version, map[string]ir.AttrValue{
				"axes": ir.AttrInts{Value: []int64{0}},
			}, 1)
			out, err := fn(node, []tensor.Tensor{newX(), opset18Int64Tensor(1)})
			if err != nil {
				t.Fatalf("%s v%d: %v", tc.op, tc.version, err)
			}
			got := out[0].(*tensor.Dense[float32])
			if !got.Shape().Equal(tc.wantShape) {
				t.Fatalf("shape = %v, want %v", got.Shape(), tc.wantShape)
			}
			assertClose(t, tc.name, got.Data(), tc.wantData, 1e-6)
		})
	}

	// 未知版本 -1、仅提供 axes 输入（无 attr）：回退到输入，仍可正确归约。
	fn := opset18Lookup(t, "ReduceMax")
	node := opset18Node("ReduceMax", -1, nil, 1)
	out, err := fn(node, []tensor.Tensor{newX(), opset18Int64Tensor(1)})
	if err != nil {
		t.Fatalf("ReduceMax version=-1 input-only: %v", err)
	}
	assertClose(t, "ReduceMax version=-1 input fallback", out[0].(*tensor.Dense[float32]).Data(), []float32{3, 6}, 1e-6)
}

// ---- Reshape allowzero ----

// TestReshapeAllowZeroOpset14 验证 Reshape-14 allowzero：
// v14+ 时 0 是显式零维；v13 即使带 allowzero 属性也按旧语义（0 复制输入维度）。
func TestReshapeAllowZeroOpset14(t *testing.T) {
	shapeTensor := func(v ...int64) *tensor.Dense[int64] { return opset18Int64Tensor(v...) }
	node := func(version int64, allowZero int64, hasAttr bool) *ir.Node {
		attrs := map[string]ir.AttrValue{}
		if hasAttr {
			attrs["allowzero"] = opset18Int(allowZero)
		}
		return opset18Node("Reshape", version, attrs, 1)
	}

	// 空输入 [0,3] 变 [3,0]：allowzero=1 合法（显式零维），结果 size=0。
	empty := tensor.NewDense[float32](tensor.Shape{0, 3}, []float32{})
	out, err := opReshape(node(14, 1, true), []tensor.Tensor{empty, shapeTensor(3, 0)})
	if err != nil {
		t.Fatalf("Reshape v14 allowzero=1 empty input: %v", err)
	}
	if !out[0].Shape().Equal(tensor.Shape{3, 0}) || out[0].Len() != 0 {
		t.Fatalf("got shape=%v len=%d, want [3 0] len=0", out[0].Shape(), out[0].Len())
	}

	// 同一 shape [3,0] 在 allowzero=0 时会把 0 复制为输入 dim1=3 → [3,3] 与 0 元素不匹配。
	if _, err := opReshape(node(14, 0, false), []tensor.Tensor{empty, shapeTensor(3, 0)}); err == nil {
		t.Fatal("Reshape v14 allowzero=0 [3,0] from [0,3]: expected size mismatch error")
	}
	// v13 忽略 allowzero 属性，仍按旧语义 → 同样不匹配。
	if _, err := opReshape(node(13, 1, true), []tensor.Tensor{empty, shapeTensor(3, 0)}); err == nil {
		t.Fatal("Reshape v13 with allowzero=1 should ignore attribute and error on size mismatch")
	}

	// 非空输入 [2,3] 用 shape [0,3]：v14 allowzero=1 是显式零维 → 输出 size 0 与输入 size 6 不匹配；
	// allowzero=0 或 v13 忽略属性时 0 复制为 dim0=2 → 保持 [2,3]。
	x := opset18FloatTensor(tensor.Shape{2, 3}, 1, 2, 3, 4, 5, 6)
	if _, err := opReshape(node(14, 1, true), []tensor.Tensor{x, shapeTensor(0, 3)}); err == nil {
		t.Fatal("Reshape v14 allowzero=1 [0,3] from [2,3]: expected size mismatch error")
	}
	for _, tc := range []struct {
		name string
		n    *ir.Node
	}{
		{"v14_default", node(14, 0, false)},
		{"v14_allowzero0", node(14, 0, true)},
		{"v13_ignores_allowzero1", node(13, 1, true)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := opReshape(tc.n, []tensor.Tensor{x, shapeTensor(0, 3)})
			if err != nil {
				t.Fatalf("Reshape: %v", err)
			}
			if !out[0].Shape().Equal(tensor.Shape{2, 3}) {
				t.Fatalf("shape = %v, want [2 3]", out[0].Shape())
			}
			assertClose(t, "Reshape"+tc.name, out[0].(*tensor.Dense[float32]).Data(), []float32{1, 2, 3, 4, 5, 6}, 1e-6)
		})
	}

	// allowzero=1 且 shape 同时含 0 与 -1：非法，无法推断。
	if _, err := opReshape(node(14, 1, true), []tensor.Tensor{empty, shapeTensor(0, -1)}); err == nil {
		t.Fatal("Reshape allowzero=1 with 0 and -1: expected error")
	}

	// allowzero=1 不含 0 的常规 -1 推断不受影响。
	out, err = opReshape(node(14, 1, true), []tensor.Tensor{x, shapeTensor(-1, 2)})
	if err != nil {
		t.Fatalf("Reshape allowzero=1 [-1,2]: %v", err)
	}
	if !out[0].Shape().Equal(tensor.Shape{3, 2}) {
		t.Fatalf("shape = %v, want [3 2]", out[0].Shape())
	}
	assertClose(t, "Reshape allowzero=1 [-1,2]", out[0].(*tensor.Dense[float32]).Data(), []float32{1, 2, 3, 4, 5, 6}, 1e-6)
}

// ---- Split-18 num_outputs ----

// TestSplitNumOutputsOpset18 验证 Split-18 的 num_outputs：
// 不可整除时前 n-1 块取 ceil(size/n)，最后一块更小（与 ONNX 参考实现一致）；
// 旧版本忽略 num_outputs；未知版本按属性存在处理。
func TestSplitNumOutputsOpset18(t *testing.T) {
	newX := func(n int) *tensor.Dense[float32] {
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(i)
		}
		return tensor.NewDense[float32](tensor.Shape{n}, data)
	}
	run := func(version int64, attrNumOutputs int, nOut int, x *tensor.Dense[float32]) ([]tensor.Tensor, error) {
		attrs := map[string]ir.AttrValue{"axis": opset18Int(0)}
		if attrNumOutputs > 0 {
			attrs["num_outputs"] = opset18Int(int64(attrNumOutputs))
		}
		node := opset18Node("Split", version, attrs, nOut)
		return opSplit(node, []tensor.Tensor{x})
	}
	shapeList := func(outs []tensor.Tensor) []int {
		got := make([]int, len(outs))
		for i, o := range outs {
			got[i] = o.Shape()[0]
		}
		return got
	}

	t.Run("v18_7_into_3", func(t *testing.T) {
		x := newX(7)
		out, err := run(18, 3, 3, x)
		if err != nil {
			t.Fatalf("Split: %v", err)
		}
		if got := shapeList(out); !reflect.DeepEqual(got, []int{3, 3, 1}) {
			t.Fatalf("split sizes = %v, want [3 3 1]", got)
		}
		if !reflect.DeepEqual(opset18ConcatFloat(out), x.Data()) {
			t.Fatalf("concatenated split data = %v, want %v", opset18ConcatFloat(out), x.Data())
		}
	})

	t.Run("v18_5_into_2", func(t *testing.T) {
		x := newX(5)
		out, err := run(18, 2, 2, x)
		if err != nil {
			t.Fatalf("Split: %v", err)
		}
		if got := shapeList(out); !reflect.DeepEqual(got, []int{3, 2}) {
			t.Fatalf("split sizes = %v, want [3 2]", got)
		}
		if !reflect.DeepEqual(opset18ConcatFloat(out), x.Data()) {
			t.Fatalf("concatenated split data = %v, want %v", opset18ConcatFloat(out), x.Data())
		}
	})

	t.Run("v18_without_attr_uses_output_count", func(t *testing.T) {
		x := newX(7)
		out, err := run(18, 0, 3, x)
		if err != nil {
			t.Fatalf("Split: %v", err)
		}
		if got := shapeList(out); !reflect.DeepEqual(got, []int{3, 3, 1}) {
			t.Fatalf("split sizes = %v, want [3 3 1]", got)
		}
	})

	t.Run("v17_ignores_num_outputs", func(t *testing.T) {
		x := newX(7)
		out, err := run(17, 3, 3, x)
		if err != nil {
			t.Fatalf("Split: %v", err)
		}
		// 旧兼容路径：splitSize=7/3=2，余数加到末块 → [2,2,3]。
		if got := shapeList(out); !reflect.DeepEqual(got, []int{2, 2, 3}) {
			t.Fatalf("split sizes = %v, want [2 2 3] (old semantics)", got)
		}
		if !reflect.DeepEqual(opset18ConcatFloat(out), x.Data()) {
			t.Fatalf("concatenated split data = %v, want %v", opset18ConcatFloat(out), x.Data())
		}
	})

	t.Run("vneg1_with_attr_uses_new_semantics", func(t *testing.T) {
		x := newX(7)
		out, err := run(-1, 3, 3, x)
		if err != nil {
			t.Fatalf("Split: %v", err)
		}
		if got := shapeList(out); !reflect.DeepEqual(got, []int{3, 3, 1}) {
			t.Fatalf("split sizes = %v, want [3 3 1]", got)
		}
	})

	t.Run("num_outputs_mismatch_and_zero", func(t *testing.T) {
		x := newX(7)
		if _, err := run(18, 3, 2, x); err == nil {
			t.Fatal("num_outputs=3 with 2 declared outputs: expected error")
		}
		node := opset18Node("Split", 18, map[string]ir.AttrValue{
			"axis":        opset18Int(0),
			"num_outputs": opset18Int(0),
		}, 2)
		if _, err := opSplit(node, []tensor.Tensor{x}); err == nil {
			t.Fatal("num_outputs=0: expected error")
		}
	})
}

// ---- LayerNormalization 多输出 ----

// TestLayerNormMultiOutputOpset17 验证 LayerNormalization 的 Mean/InvStdDev 输出：
// 形状与 X 同秩、axis 及之后维度置 1；数值与 Y 一致；单输出（Outputs 长度 1）不受影响；
// 非默认 stash_type 的多输出明确报错。
func TestLayerNormMultiOutputOpset17(t *testing.T) {
	x := opset18FloatTensor(tensor.Shape{2, 2}, 1, 2, 3, 4)
	scale := opset18FloatTensor(tensor.Shape{2}, 1, 1)
	bias := opset18FloatTensor(tensor.Shape{2}, 0, 0)
	lnNode := func(version int64, nOut int, axis int64, stashType int64) *ir.Node {
		attrs := map[string]ir.AttrValue{"axis": opset18Int(axis)}
		if stashType != 0 {
			attrs["stash_type"] = opset18Int(stashType)
		}
		return opset18Node("LayerNormalization", version, attrs, nOut)
	}
	invWant := float32(1.0 / math.Sqrt(0.25+1e-5))

	// 单输出基线（输出长度 1，只返回 Y）。
	single, err := opLayerNormalization(lnNode(17, 1, -1, 0), []tensor.Tensor{x, scale, bias})
	if err != nil {
		t.Fatalf("LayerNormalization single output: %v", err)
	}
	if len(single) != 1 {
		t.Fatalf("single-output count = %d, want 1", len(single))
	}

	// axis=-1：按行归一化，Mean/InvStdDev 形状 [2,1]。
	out, err := opLayerNormalization(lnNode(17, 3, -1, 0), []tensor.Tensor{x, scale, bias})
	if err != nil {
		t.Fatalf("LayerNormalization multi output: %v", err)
	}
	if len(out) != 3 {
		t.Fatalf("multi-output count = %d, want 3", len(out))
	}
	y := out[0].(*tensor.Dense[float32])
	mean := out[1].(*tensor.Dense[float32])
	inv := out[2].(*tensor.Dense[float32])
	assertClose(t, "LayerNorm Y", y.Data(), single[0].(*tensor.Dense[float32]).Data(), 1e-6)
	// 行内偏差为 ±0.5，乘以 invStd 后 Y = ±0.99998。
	yWant := invWant * 0.5
	assertClose(t, "LayerNorm Y[a=-1]", y.Data(), []float32{-yWant, yWant, -yWant, yWant}, 1e-6)
	if !mean.Shape().Equal(tensor.Shape{2, 1}) || !inv.Shape().Equal(tensor.Shape{2, 1}) {
		t.Fatalf("mean shape=%v inv shape=%v, want both [2 1]", mean.Shape(), inv.Shape())
	}
	assertClose(t, "LayerNorm Mean[a=-1]", mean.Data(), []float32{1.5, 3.5}, 1e-6)
	assertClose(t, "LayerNorm InvStdDev[a=-1]", inv.Data(), []float32{invWant, invWant}, 1e-6)

	// axis=0：对 axis 及之后的所有维（即全部 4 个元素）归一化，Mean/InvStdDev 形状 [1,1]。
	// 此时 scale/bias 形状为 X.shape[0:]（4 个元素）；全局均值 2.5、方差 1.25。
	scaleAxis0 := opset18FloatTensor(tensor.Shape{2, 2}, 1, 1, 1, 1)
	biasAxis0 := opset18FloatTensor(tensor.Shape{2, 2}, 0, 0, 0, 0)
	invAll := float32(1.0 / math.Sqrt(1.25+1e-5))
	outAxis0, err := opLayerNormalization(lnNode(17, 3, 0, 0), []tensor.Tensor{x, scaleAxis0, biasAxis0})
	if err != nil {
		t.Fatalf("LayerNormalization axis=0: %v", err)
	}
	mean0 := outAxis0[1].(*tensor.Dense[float32])
	inv0 := outAxis0[2].(*tensor.Dense[float32])
	if !mean0.Shape().Equal(tensor.Shape{1, 1}) || !inv0.Shape().Equal(tensor.Shape{1, 1}) {
		t.Fatalf("axis=0 mean shape=%v inv shape=%v, want both [1 1]", mean0.Shape(), inv0.Shape())
	}
	assertClose(t, "LayerNorm Mean[a=0]", mean0.Data(), []float32{2.5}, 1e-6)
	assertClose(t, "LayerNorm InvStdDev[a=0]", inv0.Data(), []float32{invAll}, 1e-6)
	assertClose(t, "LayerNorm Y[a=0]", outAxis0[0].(*tensor.Dense[float32]).Data(),
		[]float32{-1.5 * invAll, -0.5 * invAll, 0.5 * invAll, 1.5 * invAll}, 1e-6)

	// 只请求 Y+Mean（2 个输出）：返回 2 个张量，不返回 InvStdDev。
	out2, err := opLayerNormalization(lnNode(18, 2, -1, 0), []tensor.Tensor{x, scale, bias})
	if err != nil {
		t.Fatalf("LayerNormalization 2 outputs: %v", err)
	}
	if len(out2) != 2 || !out2[1].(*tensor.Dense[float32]).Shape().Equal(tensor.Shape{2, 1}) {
		t.Fatalf("2-output result: len=%d, shape1=%v; want len=2 and mean shape [2 1]", len(out2), out2[1].Shape())
	}

	// stash_type != 1 的多输出：显式报错而非静默错误 dtype；单输出不受影响。
	if _, err := opLayerNormalization(lnNode(17, 3, -1, 10), []tensor.Tensor{x, scale, bias}); err == nil {
		t.Fatal("stash_type=10 with multi outputs: expected error")
	}
	if out, err := opLayerNormalization(lnNode(17, 1, -1, 10), []tensor.Tensor{x, scale, bias}); err != nil || len(out) != 1 {
		t.Fatalf("stash_type=10 single output: out=%d err=%v, want 1 output/no error", len(out), err)
	}

	// 非法 axis：报错而不是 panic。
	if _, err := opLayerNormalization(lnNode(17, 3, 2, 0), []tensor.Tensor{x, scale, bias}); err == nil {
		t.Fatal("axis=2 for rank 2: expected error")
	}
}
