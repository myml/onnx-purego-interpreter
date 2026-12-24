package ops

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件（无 build tag）验证 UseSIMD 开关对 elementwise / activation 的影响：
// - LeakyRelu / reluDense：默认（SIMD 可用时）与 UseSIMD=false 逐位一致；
// - FusedConv 的 relu/clip/leakyrelu 与 post_scale/post_bias epilogue：
//   默认与 UseSIMD=false 在容差内一致，且输出形状正确。
// 默认构建两者都走标量路径，测试仍应通过。

func activationSIMDTestSame(got, want float32) bool {
	if math.IsNaN(float64(got)) || math.IsNaN(float64(want)) {
		return math.IsNaN(float64(got)) && math.IsNaN(float64(want))
	}
	return math.Float32bits(got) == math.Float32bits(want)
}

func activationSIMDTestCheck(t *testing.T, name string, got, want []float32, exact bool) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d vs %d", name, len(got), len(want))
	}
	for i := range got {
		if exact {
			if !activationSIMDTestSame(got[i], want[i]) {
				t.Fatalf("%s[%d]: got %v (bits %08x) want %v (bits %08x)", name, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			}
		} else {
			g, w := float64(got[i]), float64(want[i])
			if math.IsNaN(g) || math.IsNaN(w) {
				if !(math.IsNaN(g) && math.IsNaN(w)) {
					t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
				}
				continue
			}
			if d := math.Abs(g - w); d > 1e-6*math.Max(1, math.Abs(w)) {
				t.Fatalf("%s[%d]: got %v want %v diff %g", name, i, got[i], want[i], d)
			}
		}
	}
}

func activationDispatchRand(n int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]float32, n+300) // 末尾故意留非 8 倍数长度
	for i := range out {
		out[i] = rng.Float32()*8 - 4
	}
	return out
}

func activationDispatchMaxAbs(a, b []float32) float64 {
	m := 0.0
	for i := range a {
		if d := math.Abs(float64(a[i]) - float64(b[i])); d > m {
			m = d
		}
	}
	return m
}

func TestActivationUseSIMDDispatch(t *testing.T) {
	oldAct, oldConv := activeActConfig, activeConvConfig
	defer func() { activeActConfig, activeConvConfig = oldAct, oldConv }()

	on := DefaultKernelConfig()
	off := DefaultKernelConfig()
	off.UseSIMD = false

	src := activationDispatchRand(37, 21000) // 337 个元素，覆盖向量尾
	x := tensor.NewDense[float32](tensor.Shape{len(src)}, append([]float32(nil), src...))
	node := makeNode("LeakyRelu", map[string]ir.AttrValue{
		"alpha": ir.AttrFloat{Value: 0.2},
	})
	wantLeaky := make([]float32, len(src))
	for i, v := range src {
		if v >= 0 {
			wantLeaky[i] = v
		} else {
			wantLeaky[i] = v * 0.2
		}
	}
	for _, tc := range []struct {
		name string
		kc   *KernelConfig
	}{{"default", on}, {"UseSIMD=false", off}} {
		activeActConfig = tc.kc
		out, err := opLeakyRelu(node, []tensor.Tensor{x})
		if err != nil {
			t.Fatal(err)
		}
		got := out[0].(*tensor.Dense[float32]).Data()
		activationSIMDTestCheck(t, "LeakyRelu/"+tc.name, got, wantLeaky, true)

		rd := reluDense(x)
		wantRelu := make([]float32, len(src))
		for i, v := range src {
			if v > 0 {
				wantRelu[i] = v
			}
		}
		activationSIMDTestCheck(t, "reluDense/"+tc.name, rd.Data(), wantRelu, true)
	}

	// FusedConv 1-D：x [1,2,8], w [3,2,3], bias [3], pad=[1,1]。
	const N, C, L, OC, K, group = 1, 2, 8, 3, 3, 1
	const padL, padR = 1, 1
	outL := L + padL + padR - K + 1
	rng := rand.New(rand.NewSource(22000))
	xData := make([]float32, N*C*L)
	wData := make([]float32, OC*C*K)
	bData := make([]float32, OC)
	for i := range xData {
		xData[i] = rng.Float32()*4 - 2
	}
	for i := range wData {
		wData[i] = rng.Float32()*2 - 1
	}
	for i := range bData {
		bData[i] = rng.Float32()*0.4 - 0.2
	}
	ref := conv1dTestRef(xData, wData, bData, N, C, L, OC, K, group, C, OC, 1, 1, padL, outL)

	activations := []struct {
		name     string
		attrs    map[string]ir.AttrValue
		epilogue func(float32) float32
		outTol   float32
	}{
		{"relu", map[string]ir.AttrValue{"activation": ir.AttrString{Value: "relu"}},
			func(v float32) float32 {
				if v < 0 {
					return 0
				}
				return v
			}, 1e-5},
		{"clip", map[string]ir.AttrValue{
			"activation": ir.AttrString{Value: "clip"},
			"clip_min":   ir.AttrFloat{Value: -0.5},
			"clip_max":   ir.AttrFloat{Value: 0.5},
		}, func(v float32) float32 {
			if v < -0.5 {
				return -0.5
			}
			if v > 0.5 {
				return 0.5
			}
			return v
		}, 1e-5},
		{"leakyrelu", map[string]ir.AttrValue{
			"activation":      ir.AttrString{Value: "leakyrelu"},
			"leakyrelu_alpha": ir.AttrFloat{Value: 0.2},
		}, func(v float32) float32 {
			if v < 0 {
				return v * 0.2
			}
			return v
		}, 1e-5},
		{"post_affine", map[string]ir.AttrValue{
			"activation": ir.AttrString{Value: "none"},
			"post_scale": ir.AttrFloat{Value: 1.25},
			"post_bias":  ir.AttrFloat{Value: -0.5},
		}, func(v float32) float32 {
			return v*1.25 - 0.5
		}, 1e-5},
	}
	for _, ac := range activations {
		attrs := map[string]ir.AttrValue{
			"strides":   ir.AttrInts{Value: []int64{1}},
			"dilations": ir.AttrInts{Value: []int64{1}},
			"pads":      ir.AttrInts{Value: []int64{padL, padR}},
			"group":     ir.AttrInt{Value: group},
		}
		for k, v := range ac.attrs {
			attrs[k] = v
		}
		node := makeNode("FusedConv", attrs)
		inputs := []tensor.Tensor{
			tensor.NewDense[float32](tensor.Shape{N, C, L}, append([]float32(nil), xData...)),
			tensor.NewDense[float32](tensor.Shape{OC, C, K}, append([]float32(nil), wData...)),
			tensor.NewDense[float32](tensor.Shape{OC}, append([]float32(nil), bData...)),
		}
		want := make([]float32, len(ref))
		for i, v := range ref {
			want[i] = ac.epilogue(v)
		}

		var defaultOut, offOut []float32
		for _, tc := range []struct {
			name string
			kc   *KernelConfig
			dst  *[]float32
		}{{"default", on, &defaultOut}, {"UseSIMD=false", off, &offOut}} {
			activeConvConfig = tc.kc
			out, err := opFusedConv(node, inputs)
			if err != nil {
				t.Fatalf("%s/%s: %v", ac.name, tc.name, err)
			}
			got := out[0].(*tensor.Dense[float32])
			if !got.Shape().Equal(tensor.Shape{N, OC, outL}) {
				t.Fatalf("%s/%s: shape %v want [%d %d %d]", ac.name, tc.name, got.Shape(), N, OC, outL)
			}
			if d := activationDispatchMaxAbs(got.Data(), want); d > float64(ac.outTol) {
				t.Errorf("%s/%s: maxAbs=%.6g > %g", ac.name, tc.name, d, ac.outTol)
			}
			*tc.dst = append([]float32(nil), got.Data()...)
		}
		if d := activationDispatchMaxAbs(defaultOut, offOut); d > 1e-5 {
			t.Errorf("%s: default vs UseSIMD=false maxAbs=%.6g > 1e-5", ac.name, d)
		}
	}
}
