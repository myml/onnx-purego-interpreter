package onnx

import (
	"crypto/rand"
	"encoding/binary"
	"sort"
	"time"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ops"
)

// randomNodeOps 列出需要由会话级随机种子管理的随机算子。
// 这些算子的结果不能依赖进程级全局 RNG，否则不同 Session 会互相影响且无法复现。
var randomNodeOps = map[string]bool{
	"RandomNormal":      true,
	"RandomNormalLike":  true,
	"RandomUniform":     true,
	"RandomUniformLike": true,
	"Bernoulli":         true,
	"Multinomial":       true,
}

// randomSessionSeed 生成默认的会话随机基种子。
// 使用 crypto/rand 隔离不同 Session 的随机流；极端情况下回退到时间种子。
func randomSessionSeed() uint64 {
	var buf [8]byte
	if _, err := rand.Read(buf[:]); err == nil {
		return binary.LittleEndian.Uint64(buf[:])
	}
	return uint64(time.Now().UnixNano())
}

// collectRandomNodeIDs 递归遍历图与子图，为每个随机节点分配稳定序号。
// 序号只取决于模型结构，因此相同 seed 的不同 Session 得到相同派生结果。
func collectRandomNodeIDs(g *ir.Graph, ids map[*ir.Node]int, next *int) {
	if g == nil {
		return
	}
	for _, n := range g.Nodes {
		if randomNodeOps[n.OpType] {
			ids[n] = *next
			*next++
		}
		keys := make([]string, 0, len(n.Attrs))
		for k := range n.Attrs {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			if ag, ok := n.Attrs[k].(*ir.AttrGraph); ok && ag != nil && ag.Value != nil {
				collectRandomNodeIDs(ag.Value, ids, next)
			}
		}
	}
}

// deriveRandomSeed 使用 splitmix64 从会话 seed、运行序号和节点序号派生节点种子。
// 这样多个无 seed 的随机节点不会共用同一条随机流，同一次 Run 中的不同节点结果互相去相关。
func deriveRandomSeed(base, run uint64, nodeID int) uint64 {
	x := base ^ (run * 0x9e3779b97f4a7c15) ^ (uint64(nodeID+1) * 0xbf58476d1ce4e5b9)
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// beginRun 在每次顶层 Run 开始时推进随机运行序号。
// 固定 seed 模式下序号保持不变，从而多次 Run 结果一致；默认模式下每次 Run 使用不同的派生种子。
func (s *Session) beginRun() {
	if s.randomFixed {
		s.randomRun = 0
		return
	}
	s.randomRun++
}

// nodeForExecution 为本次执行准备节点。
// 无模型 seed 的随机节点会得到一个仅用于本次调用的节点副本，并写入引擎内部种子属性；
// 原 IR 节点不会被修改，因此模型每次加载后仍可重复推导出相同结构。
func (s *Session) nodeForExecution(node *ir.Node) *ir.Node {
	if node == nil {
		return nil
	}
	id, ok := s.randomNodeIDs[node]
	if !ok {
		return node
	}
	// 节点自带 seed 时遵循 ONNX 语义，不再覆盖。
	if _, hasSeed := node.Attrs["seed"]; hasSeed {
		return node
	}
	if _, hasEngineSeed := node.Attrs[ops.EngineRandomSeedAttr]; hasEngineSeed {
		return node
	}
	seed := deriveRandomSeed(s.randomBaseSeed, s.randomRun, id)
	attrs := make(map[string]ir.AttrValue, len(node.Attrs)+1)
	for k, v := range node.Attrs {
		attrs[k] = v
	}
	attrs[ops.EngineRandomSeedAttr] = ir.AttrInt{Value: int64(seed)}
	cp := *node
	cp.Attrs = attrs
	return &cp
}
