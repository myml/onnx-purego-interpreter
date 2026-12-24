package ops

import (
	"math"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 以下测试覆盖随机算子的形状、dtype、统计分布和 seed 可复现性。
// 随机算子不能像确定性算子那样直接与 ONNX Runtime 做逐元素对比，
// 因此这里校验分布性质，并用固定 seed 验证重复调用结果一致。

func TestRandomNormalLike(t *testing.T) {
	input := tensor.NewDense[float32](tensor.Shape{2000}, make([]float32, 2000))
	node := makeNode("RandomNormalLike", map[string]ir.AttrValue{
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeFloat32)},
		"mean":  ir.AttrFloat{Value: 2},
		"scale": ir.AttrFloat{Value: 0.5},
		"seed":  ir.AttrFloat{Value: 123},
	})
	out1, err := opRandomNormalLike(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	out2, err := opRandomNormalLike(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	got1 := out1[0].(*tensor.Dense[float32])
	got2 := out2[0].(*tensor.Dense[float32])
	if !got1.Shape().Equal(tensor.Shape{2000}) {
		t.Fatalf("RandomNormalLike shape: got %v, want [2000]", got1.Shape())
	}
	if got1.DType() != tensor.DTypeFloat32 {
		t.Fatalf("RandomNormalLike dtype: got %v, want float32", got1.DType())
	}
	assertClose(t, "RandomNormalLike seed", got1.Data(), got2.Data(), 0)

	// 2000 个样本的均值和标准差应接近 mean/scale。
	var sum, sumSq float64
	for _, v := range got1.Data() {
		sum += float64(v)
		sumSq += float64(v) * float64(v)
	}
	mean := sum / float64(len(got1.Data()))
	std := math.Sqrt(sumSq/float64(len(got1.Data())) - mean*mean)
	if math.Abs(mean-2) > 0.08 {
		t.Fatalf("RandomNormalLike mean: got %f, want 2 ±0.08", mean)
	}
	if math.Abs(std-0.5) > 0.06 {
		t.Fatalf("RandomNormalLike std: got %f, want 0.5 ±0.06", std)
	}

	// 不同 seed 应该产生不同序列。
	other := makeNode("RandomNormalLike", map[string]ir.AttrValue{
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeFloat32)},
		"seed":  ir.AttrFloat{Value: 124},
	})
	out3, err := opRandomNormalLike(other, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	if assertSameFloat32Data(got1.Data(), out3[0].(*tensor.Dense[float32]).Data()) {
		t.Fatal("different seeds produced identical data")
	}

	// dtype 未指定时应继承浮点输入的数据类型。
	defaultCase := makeNode("RandomNormalLike", nil)
	out4, err := opRandomNormalLike(defaultCase, []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{2, 3}, make([]float32, 6)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if out4[0].(*tensor.Dense[float32]).Shape().NDim() != 2 {
		t.Fatalf("RandomNormalLike default dtype shape: got %v", out4[0].Shape())
	}
	if out4[0].DType() != tensor.DTypeFloat32 {
		t.Fatalf("RandomNormalLike default dtype: got %v, want float32", out4[0].DType())
	}
}

func TestRandomNormal(t *testing.T) {
	node := makeNode("RandomNormal", map[string]ir.AttrValue{
		"shape": ir.AttrInts{Value: []int64{2000}},
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeFloat32)},
		"mean":  ir.AttrFloat{Value: 0},
		"scale": ir.AttrFloat{Value: 1},
		"seed":  ir.AttrFloat{Value: 42},
	})
	out1, err := opRandomNormal(node, nil)
	if err != nil {
		t.Fatal(err)
	}
	out2, err := opRandomNormal(node, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := out1[0].(*tensor.Dense[float32])
	if !got.Shape().Equal(tensor.Shape{2000}) {
		t.Fatalf("RandomNormal shape: got %v", got.Shape())
	}
	assertClose(t, "RandomNormal seed", got.Data(), out2[0].(*tensor.Dense[float32]).Data(), 0)

	var sum float64
	for _, v := range got.Data() {
		sum += float64(v)
	}
	if mean := sum / float64(len(got.Data())); math.Abs(mean) > 0.1 {
		t.Fatalf("RandomNormal mean: got %f, want 0 ±0.1", mean)
	}

	// float64 输出，以及默认 dtype=float32。
	doubleCase := makeNode("RandomNormal", map[string]ir.AttrValue{
		"shape": ir.AttrInts{Value: []int64{2, 2}},
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeFloat64)},
		"seed":  ir.AttrFloat{Value: 7},
	})
	outDouble, err := opRandomNormal(doubleCase, nil)
	if err != nil {
		t.Fatal(err)
	}
	if outDouble[0].DType() != tensor.DTypeFloat64 {
		t.Fatalf("RandomNormal float64 dtype: got %v", outDouble[0].DType())
	}
	if outDouble[0].(*tensor.Dense[float64]).Len() != 4 {
		t.Fatalf("RandomNormal float64 len: got %d, want 4", outDouble[0].(*tensor.Dense[float64]).Len())
	}

	// 缺失/负数 shape 和不支持的 dtype 都应该报错。
	if _, err := opRandomNormal(makeNode("RandomNormal", nil), nil); err == nil {
		t.Fatal("RandomNormal: expected error for missing shape")
	}
	badShape := makeNode("RandomNormal", map[string]ir.AttrValue{
		"shape": ir.AttrInts{Value: []int64{-1}},
	})
	if _, err := opRandomNormal(badShape, nil); err == nil {
		t.Fatal("RandomNormal: expected error for negative shape")
	}
	badDType := makeNode("RandomNormal", map[string]ir.AttrValue{
		"shape": ir.AttrInts{Value: []int64{2}},
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeInt32)},
	})
	if _, err := opRandomNormal(badDType, nil); err == nil {
		t.Fatal("RandomNormal: expected error for int32 output")
	}
}

func TestRandomUniformAndLike(t *testing.T) {
	uniform := makeNode("RandomUniform", map[string]ir.AttrValue{
		"shape": ir.AttrInts{Value: []int64{4000}},
		"low":   ir.AttrFloat{Value: 2},
		"high":  ir.AttrFloat{Value: 5},
		"seed":  ir.AttrFloat{Value: 9},
	})
	out, err := opRandomUniform(uniform, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := out[0].(*tensor.Dense[float32])
	var sum float64
	for _, v := range got.Data() {
		if v < 2 || v >= 5 {
			t.Fatalf("RandomUniform value out of range: %f", v)
		}
		sum += float64(v)
	}
	if mean := sum / float64(len(got.Data())); math.Abs(mean-3.5) > 0.1 {
		t.Fatalf("RandomUniform mean: got %f, want 3.5 ±0.1", mean)
	}

	like := makeNode("RandomUniformLike", map[string]ir.AttrValue{
		"low":  ir.AttrFloat{Value: -1},
		"high": ir.AttrFloat{Value: 1},
		"seed": ir.AttrFloat{Value: 9},
	})
	likeOut, err := opRandomUniformLike(like, []tensor.Tensor{
		tensor.NewDense[float64](tensor.Shape{2, 3}, make([]float64, 6)),
	})
	if err != nil {
		t.Fatal(err)
	}
	likeData := likeOut[0].(*tensor.Dense[float64])
	if !likeData.Shape().Equal(tensor.Shape{2, 3}) {
		t.Fatalf("RandomUniformLike shape: got %v", likeData.Shape())
	}
	if likeData.DType() != tensor.DTypeFloat64 {
		t.Fatalf("RandomUniformLike dtype: got %v, want float64", likeData.DType())
	}
	for _, v := range likeData.Data() {
		if v < -1 || v >= 1 {
			t.Fatalf("RandomUniformLike value out of range: %f", v)
		}
	}
	if _, err := opRandomUniform(makeNode("RandomUniform", nil), nil); err == nil {
		t.Fatal("RandomUniform: expected error for missing shape")
	}
}

func TestBernoulli(t *testing.T) {
	// 0 一定失败，1 一定成功，0.5 用于统计检验。
	input := tensor.NewDense[float32](tensor.Shape{4}, []float32{0, 1, 0.5, 0.5})
	node := makeNode("Bernoulli", map[string]ir.AttrValue{
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeFloat32)},
		"seed":  ir.AttrFloat{Value: 11},
	})
	out, err := opBernoulli(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	got := out[0].(*tensor.Dense[float32])
	if !got.Shape().Equal(tensor.Shape{4}) {
		t.Fatalf("Bernoulli shape: got %v", got.Shape())
	}
	if got.Data()[0] != 0 || got.Data()[1] != 1 {
		t.Fatalf("Bernoulli deterministic probabilities: got %v", got.Data())
	}
	for _, v := range got.Data() {
		if v != 0 && v != 1 {
			t.Fatalf("Bernoulli output is not 0/1: %v", v)
		}
	}

	// 用固定 seed 重复运行，结果必须一致。
	out2, err := opBernoulli(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "Bernoulli seed", got.Data(), out2[0].(*tensor.Dense[float32]).Data(), 0)

	// p=0.5 的大样本均值应接近 0.5，同时验证 dtype=int64。
	const n = 2000
	probs := make([]float32, n)
	for i := range probs {
		probs[i] = 0.5
	}
	intNode := makeNode("Bernoulli", map[string]ir.AttrValue{
		"dtype": ir.AttrInt{Value: int64(tensor.DTypeInt64)},
		"seed":  ir.AttrFloat{Value: 5},
	})
	intOut, err := opBernoulli(intNode, []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{n}, probs),
	})
	if err != nil {
		t.Fatal(err)
	}
	intData := intOut[0].(*tensor.Dense[int64]).Data()
	ones := 0
	for _, v := range intData {
		if v != 0 && v != 1 {
			t.Fatalf("Bernoulli int output is not 0/1: %v", v)
		}
		ones += int(v)
	}
	if mean := float64(ones) / float64(n); math.Abs(mean-0.5) > 0.05 {
		t.Fatalf("Bernoulli mean: got %f, want 0.5 ±0.05", mean)
	}

	if _, err := opBernoulli(makeNode("Bernoulli", nil), []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{2}, []float32{-0.1, 0.5}),
	}); err == nil {
		t.Fatal("Bernoulli: expected error for negative probability")
	}
}

func TestMultinomial(t *testing.T) {
	// 每行只有一个类别有概率时，采样结果是确定的。
	input := tensor.NewDense[float32](tensor.Shape{2, 2}, []float32{0, 1, 1, 0})
	node := makeNode("Multinomial", map[string]ir.AttrValue{
		"sample_size": ir.AttrInt{Value: 3},
		"seed":        ir.AttrFloat{Value: 21},
	})
	out, err := opMultinomial(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	got := out[0].(*tensor.Dense[int32])
	if !got.Shape().Equal(tensor.Shape{2, 3}) {
		t.Fatalf("Multinomial shape: got %v, want [2 3]", got.Shape())
	}
	assertInt32Data(t, "Multinomial", got.Data(), []int32{1, 1, 1, 0, 0, 0})

	// dtype=int64。
	longNode := makeNode("Multinomial", map[string]ir.AttrValue{
		"sample_size": ir.AttrInt{Value: 2},
		"dtype":       ir.AttrInt{Value: int64(tensor.DTypeInt64)},
	})
	longOut, err := opMultinomial(longNode, []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{1, 3}, []float32{0.2, 0.3, 0.5}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if longOut[0].DType() != tensor.DTypeInt64 || !longOut[0].Shape().Equal(tensor.Shape{1, 2}) {
		t.Fatalf("Multinomial int64 result: dtype=%v shape=%v", longOut[0].DType(), longOut[0].Shape())
	}

	if _, err := opMultinomial(makeNode("Multinomial", nil), []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{3}, []float32{0.2, 0.3, 0.5}),
	}); err == nil {
		t.Fatal("Multinomial: expected error for 1-D input")
	}
	if _, err := opMultinomial(makeNode("Multinomial", nil), []tensor.Tensor{
		tensor.NewDense[float32](tensor.Shape{1, 2}, []float32{0, 0}),
	}); err == nil {
		t.Fatal("Multinomial: expected error for zero probability row")
	}
}

func assertSameFloat32Data(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func assertInt32Data(t *testing.T, name string, got, want []int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch %d vs %d", name, len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("%s[%d]: got %d want %d", name, i, got[i], want[i])
		}
	}
}

// TestRandomNormalLikeEngineSeed 验证引擎内部种子属性优先且可复现。
func TestRandomNormalLikeEngineSeed(t *testing.T) {
	input := tensor.NewDense[float32](tensor.Shape{4}, make([]float32, 4))
	node := &ir.Node{OpType: "RandomNormalLike", Attrs: map[string]ir.AttrValue{
		EngineRandomSeedAttr: ir.AttrInt{Value: 987654321},
	}}
	out1, err := opRandomNormalLike(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	out2, err := opRandomNormalLike(node, []tensor.Tensor{input})
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "RandomNormalLike engine seed", out1[0].(*tensor.Dense[float32]).Data(), out2[0].(*tensor.Dense[float32]).Data(), 0)
}
