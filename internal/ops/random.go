package ops

import (
	"fmt"
	"math"
	rand "math/rand/v2"
	"sort"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// randomSeedMix 用于把单个 seed 属性扩散成 PCG 需要的两个种子，
// 避免相同或相邻的 seed 产生过于接近的随机序列。
const randomSeedMix uint64 = 0x9e3779b97f4a7c15

// EngineRandomSeedAttr 是引擎在每次 Run 时注入的内部节点属性名。
// 它使用 64 位整数种子，避免 ONNX FLOAT seed 属性的精度损失；
// 只存在于本次执行的节点副本中，不会写回原始模型 IR。
const EngineRandomSeedAttr = "__engine_random_seed"

// randomStream 封装一次随机算子调用所用的随机源。
// 当节点提供 seed 属性时使用本地 PCG，保证同一 seed 的调用可复现；
// 未提供 seed 时使用 math/rand/v2 的进程级随机源。
type randomStream struct {
	rng *rand.Rand
}

// newRandomStream 根据节点属性创建随机源。
// ONNX 的 seed 属性类型是 FLOAT，这里按位模式转换为 PCG 种子。
func newRandomStream(node *ir.Node) *randomStream {
	// 引擎注入的会话级派生种子优先于节点 seed 属性（引擎只在节点没有 seed 时注入）。
	if attr, ok := node.Attrs[EngineRandomSeedAttr]; ok {
		if seed, ok := attr.(ir.AttrInt); ok {
			v := uint64(seed.Value)
			return &randomStream{
				rng: rand.New(rand.NewPCG(v, v^randomSeedMix)),
			}
		}
	}
	if attr, ok := node.Attrs["seed"]; ok {
		if seed, ok := attr.(ir.AttrFloat); ok {
			bits := math.Float64bits(float64(seed.Value))
			return &randomStream{
				rng: rand.New(rand.NewPCG(bits, bits^randomSeedMix)),
			}
		}
	}
	return &randomStream{}
}

// normal 返回标准正态分布样本。
func (s *randomStream) normal() float64 {
	if s.rng != nil {
		return s.rng.NormFloat64()
	}
	return rand.NormFloat64()
}

// uniform 返回 [0, 1) 上的均匀分布样本。
func (s *randomStream) uniform() float64 {
	if s.rng != nil {
		return s.rng.Float64()
	}
	return rand.Float64()
}

// randomOutputDType 读取 dtype 属性；未指定时返回 def。
func randomOutputDType(node *ir.Node, def tensor.DType) tensor.DType {
	if attr, ok := node.Attrs["dtype"]; ok {
		if dtype, ok := attr.(ir.AttrInt); ok {
			return tensor.DType(dtype.Value)
		}
	}
	return def
}

// isRandomFloatDType 判断是否是当前运行时支持的浮点输出类型。
func isRandomFloatDType(dtype tensor.DType) bool {
	return dtype == tensor.DTypeFloat32 || dtype == tensor.DTypeFloat64
}

// randomShapeFromAttr 把 RandomNormal/RandomUniform 的 shape 属性转换为张量形状，
// 并拒绝负数维度。
func randomShapeFromAttr(node *ir.Node) (tensor.Shape, error) {
	attr, ok := node.Attrs["shape"]
	if !ok {
		return nil, fmt.Errorf("missing shape attribute")
	}
	ints, ok := attr.(ir.AttrInts)
	if !ok {
		return nil, fmt.Errorf("shape attribute is not int64[]")
	}
	shape := make(tensor.Shape, len(ints.Value))
	for i, dim := range ints.Value {
		if dim < 0 {
			return nil, fmt.Errorf("negative dimension %d at axis %d", dim, i)
		}
		shape[i] = int(dim)
	}
	return shape, nil
}

// randomFloatTensor 按指定 dtype 生成浮点随机张量。
// draw 接收同一个随机流，保证一次调用中的随机序列顺序固定。
func randomFloatTensor(shape tensor.Shape, dtype tensor.DType, stream *randomStream, draw func(*randomStream) float64) (tensor.Tensor, error) {
	n := shape.Size()
	switch dtype {
	case tensor.DTypeFloat32:
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(draw(stream))
		}
		return tensor.NewDense[float32](shape, data), nil
	case tensor.DTypeFloat64:
		data := make([]float64, n)
		for i := range data {
			data[i] = draw(stream)
		}
		return tensor.NewDense[float64](shape, data), nil
	default:
		return nil, fmt.Errorf("unsupported output dtype %s", dtype)
	}
}

// opRandomNormal 实现 ONNX RandomNormal：按 shape 属性生成正态分布张量。
func opRandomNormal(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	shape, err := randomShapeFromAttr(node)
	if err != nil {
		return nil, fmt.Errorf("RandomNormal: %w", err)
	}
	dtype := randomOutputDType(node, tensor.DTypeFloat32)
	if !isRandomFloatDType(dtype) {
		return nil, fmt.Errorf("RandomNormal: unsupported output dtype %s", dtype)
	}
	mean := float64(node.GetAttrFloat("mean", 0))
	scale := float64(node.GetAttrFloat("scale", 1))
	stream := newRandomStream(node)
	out, err := randomFloatTensor(shape, dtype, stream, func(s *randomStream) float64 {
		return mean + scale*s.normal()
	})
	if err != nil {
		return nil, fmt.Errorf("RandomNormal: %w", err)
	}
	return []tensor.Tensor{out}, nil
}

// opRandomNormalLike 实现 ONNX RandomNormalLike：输出形状跟随输入张量。
// 这是当前 MeloTTS VITS 模型需要的随机算子。
func opRandomNormalLike(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 1 || inputs[0] == nil {
		return nil, fmt.Errorf("RandomNormalLike: missing input")
	}
	dtype := randomOutputDType(node, inputs[0].DType())
	if !isRandomFloatDType(dtype) {
		return nil, fmt.Errorf("RandomNormalLike: unsupported output dtype %s", dtype)
	}
	mean := float64(node.GetAttrFloat("mean", 0))
	scale := float64(node.GetAttrFloat("scale", 1))
	shape := inputs[0].Shape().Clone()
	stream := newRandomStream(node)
	out, err := randomFloatTensor(shape, dtype, stream, func(s *randomStream) float64 {
		return mean + scale*s.normal()
	})
	if err != nil {
		return nil, fmt.Errorf("RandomNormalLike: %w", err)
	}
	return []tensor.Tensor{out}, nil
}

// opRandomUniform 实现 ONNX RandomUniform：按 shape 属性生成 [low, high) 均匀分布张量。
func opRandomUniform(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	shape, err := randomShapeFromAttr(node)
	if err != nil {
		return nil, fmt.Errorf("RandomUniform: %w", err)
	}
	dtype := randomOutputDType(node, tensor.DTypeFloat32)
	if !isRandomFloatDType(dtype) {
		return nil, fmt.Errorf("RandomUniform: unsupported output dtype %s", dtype)
	}
	low := float64(node.GetAttrFloat("low", 0))
	high := float64(node.GetAttrFloat("high", 1))
	span := high - low
	stream := newRandomStream(node)
	out, err := randomFloatTensor(shape, dtype, stream, func(s *randomStream) float64 {
		return low + span*s.uniform()
	})
	if err != nil {
		return nil, fmt.Errorf("RandomUniform: %w", err)
	}
	return []tensor.Tensor{out}, nil
}

// opRandomUniformLike 实现 ONNX RandomUniformLike：输出形状跟随输入张量。
func opRandomUniformLike(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 1 || inputs[0] == nil {
		return nil, fmt.Errorf("RandomUniformLike: missing input")
	}
	dtype := randomOutputDType(node, inputs[0].DType())
	if !isRandomFloatDType(dtype) {
		return nil, fmt.Errorf("RandomUniformLike: unsupported output dtype %s", dtype)
	}
	low := float64(node.GetAttrFloat("low", 0))
	high := float64(node.GetAttrFloat("high", 1))
	span := high - low
	shape := inputs[0].Shape().Clone()
	stream := newRandomStream(node)
	out, err := randomFloatTensor(shape, dtype, stream, func(s *randomStream) float64 {
		return low + span*s.uniform()
	})
	if err != nil {
		return nil, fmt.Errorf("RandomUniformLike: %w", err)
	}
	return []tensor.Tensor{out}, nil
}

// opBernoulli 实现 ONNX Bernoulli：按输入概率生成 0/1 张量。
func opBernoulli(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 1 || inputs[0] == nil {
		return nil, fmt.Errorf("Bernoulli: missing input")
	}
	probs, err := randomFloat64s(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("Bernoulli: %w", err)
	}
	stream := newRandomStream(node)
	samples := make([]uint8, len(probs))
	for i, p := range probs {
		if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 || p > 1 {
			return nil, fmt.Errorf("Bernoulli: probability at index %d is out of range: %v", i, p)
		}
		if stream.uniform() < p {
			samples[i] = 1
		}
	}
	dtype := randomOutputDType(node, inputs[0].DType())
	out, err := bernoulliOutput(inputs[0].Shape().Clone(), dtype, samples)
	if err != nil {
		return nil, fmt.Errorf("Bernoulli: %w", err)
	}
	return []tensor.Tensor{out}, nil
}

// bernoulliOutput 把 0/1 样本转换为 dtype 指定的输出张量。
// 运行时用 Dense[uint8] 表示 bool，与现有初始化和比较算子的约定一致。
func bernoulliOutput(shape tensor.Shape, dtype tensor.DType, samples []uint8) (tensor.Tensor, error) {
	switch dtype {
	case tensor.DTypeFloat32:
		data := make([]float32, len(samples))
		for i, v := range samples {
			data[i] = float32(v)
		}
		return tensor.NewDense[float32](shape, data), nil
	case tensor.DTypeFloat64:
		data := make([]float64, len(samples))
		for i, v := range samples {
			data[i] = float64(v)
		}
		return tensor.NewDense[float64](shape, data), nil
	case tensor.DTypeInt32:
		data := make([]int32, len(samples))
		for i, v := range samples {
			data[i] = int32(v)
		}
		return tensor.NewDense[int32](shape, data), nil
	case tensor.DTypeInt64:
		data := make([]int64, len(samples))
		for i, v := range samples {
			data[i] = int64(v)
		}
		return tensor.NewDense[int64](shape, data), nil
	case tensor.DTypeUint8, tensor.DTypeBool:
		return tensor.NewDense[uint8](shape, samples), nil
	default:
		return nil, fmt.Errorf("unsupported output dtype %s", dtype)
	}
}

// opMultinomial 实现 ONNX Multinomial：按每行概率分布进行有放回采样。
func opMultinomial(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 1 || inputs[0] == nil {
		return nil, fmt.Errorf("Multinomial: missing input")
	}
	shape := inputs[0].Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("Multinomial: input must be 2-D [batch, classes], got %v", shape)
	}
	batch, classes := shape[0], shape[1]
	if batch < 0 || classes <= 0 {
		return nil, fmt.Errorf("Multinomial: invalid input shape %v", shape)
	}
	probs, err := randomFloat64s(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("Multinomial: %w", err)
	}
	sampleSize := int(node.GetAttrInt("sample_size", 1))
	if sampleSize < 0 {
		return nil, fmt.Errorf("Multinomial: sample_size must be non-negative, got %d", sampleSize)
	}
	dtype := randomOutputDType(node, tensor.DTypeInt32)
	if dtype != tensor.DTypeInt32 && dtype != tensor.DTypeInt64 {
		return nil, fmt.Errorf("Multinomial: unsupported output dtype %s", dtype)
	}

	stream := newRandomStream(node)
	samples := make([]int64, batch*sampleSize)
	cumulative := make([]float64, classes)
	for b := 0; b < batch; b++ {
		row := probs[b*classes : (b+1)*classes]
		total := 0.0
		for c, p := range row {
			if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
				return nil, fmt.Errorf("Multinomial: invalid probability at row %d, class %d: %v", b, c, p)
			}
			total += p
			cumulative[c] = total
		}
		if total <= 0 {
			return nil, fmt.Errorf("Multinomial: row %d has zero total probability", b)
		}
		for s := 0; s < sampleSize; s++ {
			u := stream.uniform() * total
			idx := sort.Search(classes, func(i int) bool { return cumulative[i] > u })
			if idx >= classes {
				idx = classes - 1
			}
			samples[b*sampleSize+s] = int64(idx)
		}
	}

	outShape := tensor.Shape{batch, sampleSize}
	switch dtype {
	case tensor.DTypeInt32:
		data := make([]int32, len(samples))
		for i, v := range samples {
			data[i] = int32(v)
		}
		return []tensor.Tensor{tensor.NewDense[int32](outShape, data)}, nil
	case tensor.DTypeInt64:
		return []tensor.Tensor{tensor.NewDense[int64](outShape, samples)}, nil
	default:
		return nil, fmt.Errorf("Multinomial: unsupported output dtype %s", dtype)
	}
}

// randomFloat64s 把浮点输入张量读成 float64 切片；当前只接受 float32/float64。
func randomFloat64s(t tensor.Tensor) ([]float64, error) {
	switch x := t.(type) {
	case *tensor.Dense[float32]:
		data := x.Data()
		out := make([]float64, len(data))
		for i, v := range data {
			out[i] = float64(v)
		}
		return out, nil
	case *tensor.Dense[float64]:
		return x.Data(), nil
	default:
		return nil, fmt.Errorf("unsupported input type %T", t)
	}
}
