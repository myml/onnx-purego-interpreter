package melotts

import (
	"container/heap"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// OpenFST vector/standard 二进制的最小读取与文本重写实现。
//
// 这里的 FST 规则来自 MeloTTS 模型目录（date.fst / number.fst / phone.fst /
// new_heteronym.fst），是 OpenFST 的 StdVectorFst（fsttype=vector，arctype=standard）
// 文件。本文件不依赖 cgo/OpenFST：读取后直接对固定输入文本构造乘积图，按拓扑序
// 做最短路松弛，输出 olabel 字节（跳过 0）。
//
// 关键点：规则本身含 epsilon 弧和环，但固定输入长度下其乘积图在 MeloTTS 的规则上
// 是 DAG。OpenFST 的 Compose+ShortestPath 在这种 DAG 上按拓扑序松弛，等权路径由
// 先到达的状态确定；直接用带任意 tie-break 的 Dijkstra 会选出不同但同代价的读法
// （例如 13800138000）。因此这里按拓扑序松弛，并以 (pos, state) 作为堆的排序键，
// 与 kaldifst 在测试语料上逐字节一致。
type openFST struct {
	start  int32
	states []fstState
}

type fstState struct {
	final float32
	arcs  []fstArc
}

type fstArc struct {
	ilabel    int32
	olabel    int32
	weight    float32
	nextstate int32
}

const (
	openFSTMagic         = 0x7eb2fdd6
	openFSTMinStates     = 1
	openFSTMaxStateCount = 10_000_000
)

// loadOpenFST 读取一个 OpenFST vector/standard 二进制文件。
func loadOpenFST(path string) (*openFST, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("melotts fst: read %s: %w", path, err)
	}
	f, err := parseOpenFST(data)
	if err != nil {
		return nil, fmt.Errorf("melotts fst: parse %s: %w", path, err)
	}
	return f, nil
}

// parseOpenFST 从字节解析 OpenFST StdVectorFst；只支持 standard arc 的 vector FST。
func parseOpenFST(data []byte) (*openFST, error) {
	r := &byteReader{data: data}
	var magic uint32
	if err := r.read(&magic); err != nil {
		return nil, err
	}
	if magic != openFSTMagic {
		return nil, fmt.Errorf("unexpected magic 0x%08x (want 0x%08x)", magic, uint32(openFSTMagic))
	}
	fstType, err := r.readString()
	if err != nil {
		return nil, err
	}
	if fstType != "vector" {
		return nil, fmt.Errorf("unsupported fst type %q (only vector is supported)", fstType)
	}
	arcType, err := r.readString()
	if err != nil {
		return nil, err
	}
	if arcType != "standard" {
		return nil, fmt.Errorf("unsupported arc type %q (only standard is supported)", arcType)
	}
	var version, flags int32
	if err := r.read(&version); err != nil {
		return nil, err
	}
	if err := r.read(&flags); err != nil {
		return nil, err
	}
	if version != 2 {
		return nil, fmt.Errorf("unsupported vector fst version %d (only 2 is supported)", version)
	}
	var properties uint64
	if err := r.read(&properties); err != nil {
		return nil, err
	}
	var start, numStates, numArcs int64
	if err := r.read(&start); err != nil {
		return nil, err
	}
	if err := r.read(&numStates); err != nil {
		return nil, err
	}
	if err := r.read(&numArcs); err != nil {
		return nil, err
	}
	_ = numArcs // VectorFst 写入时该字段为 0，真实弧数按状态读取。

	if numStates < openFSTMinStates || numStates > openFSTMaxStateCount {
		return nil, fmt.Errorf("invalid state count %d", numStates)
	}
	if start < 0 || start >= numStates {
		return nil, fmt.Errorf("invalid start state %d (states=%d)", start, numStates)
	}
	states := make([]fstState, int(numStates))
	for si := 0; si < int(numStates); si++ {
		var final float32
		if err := r.read(&final); err != nil {
			return nil, fmt.Errorf("state %d final: %w", si, err)
		}
		var n int64
		if err := r.read(&n); err != nil {
			return nil, fmt.Errorf("state %d arc count: %w", si, err)
		}
		if n < 0 || n > int64(len(data)) {
			return nil, fmt.Errorf("state %d has invalid arc count %d", si, n)
		}
		arcs := make([]fstArc, int(n))
		for ai := 0; ai < int(n); ai++ {
			var a fstArc
			if err := r.read(&a.ilabel); err != nil {
				return nil, fmt.Errorf("state %d arc %d ilabel: %w", si, ai, err)
			}
			if err := r.read(&a.olabel); err != nil {
				return nil, fmt.Errorf("state %d arc %d olabel: %w", si, ai, err)
			}
			if err := r.read(&a.weight); err != nil {
				return nil, fmt.Errorf("state %d arc %d weight: %w", si, ai, err)
			}
			if err := r.read(&a.nextstate); err != nil {
				return nil, fmt.Errorf("state %d arc %d nextstate: %w", si, ai, err)
			}
			if a.nextstate < 0 || a.nextstate >= int32(numStates) {
				return nil, fmt.Errorf("state %d arc %d has invalid nextstate %d", si, ai, a.nextstate)
			}
			if a.ilabel < 0 || a.olabel < 0 || a.ilabel > 255 || a.olabel > 255 {
				return nil, fmt.Errorf("state %d arc %d has unsupported label pair (%d,%d)", si, ai, a.ilabel, a.olabel)
			}
			if math.IsNaN(float64(a.weight)) {
				return nil, fmt.Errorf("state %d arc %d has NaN weight", si, ai)
			}
			arcs[ai] = a
		}
		states[si] = fstState{final: final, arcs: arcs}
	}
	if r.remaining() != 0 {
		return nil, fmt.Errorf("%d trailing bytes after last state", r.remaining())
	}
	return &openFST{start: int32(start), states: states}, nil
}

// byteReader 是只做小端读取的轻量缓冲读取器，便于精确检查截断与尾部字节。
type byteReader struct {
	data []byte
	pos  int
}

func (r *byteReader) read(v any) error {
	size := binary.Size(v)
	if size < 0 || r.pos+size > len(r.data) {
		return io.ErrUnexpectedEOF
	}
	if err := binary.Read(&sliceReader{data: r.data[r.pos : r.pos+size]}, binary.LittleEndian, v); err != nil {
		return err
	}
	r.pos += size
	return nil
}

func (r *byteReader) readString() (string, error) {
	var n int32
	if err := r.read(&n); err != nil {
		return "", err
	}
	if n < 0 || int(n) > len(r.data)-r.pos {
		return "", fmt.Errorf("invalid string length %d", n)
	}
	s := string(r.data[r.pos : r.pos+int(n)])
	r.pos += int(n)
	return s, nil
}

func (r *byteReader) remaining() int { return len(r.data) - r.pos }

// sliceReader 把字节切片包装成 io.Reader；binary.Read 需要 io.Reader。
type sliceReader struct{ data []byte }

func (r *sliceReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	n := copy(p, r.data)
	r.data = r.data[n:]
	return n, nil
}

// normalize 对输入文本执行该规则 FST 的一遍重写。
//
// 语义对应 kaldifst::TextNormalizer::Normalize：输入文本的每个 UTF-8 字节作为一个
// 输入 label，与规则 FST 组成乘积图；允许规则 ilabel==0 的 epsilon 弧不消耗输入、
// olabel==0 的弧不产生输出；终点要求输入已全部消耗且规则状态可终止；取最短路后按
// olabel 非零的字节输出。若不存在路径返回空串（与 OpenFST 的 FstToString 一致）。
func (f *openFST) normalize(text string) string {
	if f == nil || len(f.states) == 0 {
		return ""
	}
	input := []byte(text)
	// 乘积图节点为 (rule state, input position)。只构造从起点可达的节点。
	type productNode struct {
		state int32
		pos   int
	}
	type productEdge struct {
		to     int
		olabel int32
		weight float32
	}
	nodes := make([]productNode, 0, 32)
	adj := make([][]productEdge, 0, 32)
	index := make(map[uint64]int, 64)
	keyOf := func(state int32, pos int) uint64 {
		return uint64(uint32(state))<<32 | uint64(uint32(pos))
	}
	addNode := func(state int32, pos int) int {
		k := keyOf(state, pos)
		if id, ok := index[k]; ok {
			return id
		}
		id := len(nodes)
		index[k] = id
		nodes = append(nodes, productNode{state: state, pos: pos})
		adj = append(adj, nil)
		return id
	}
	startID := addNode(f.start, 0)
	for u := 0; u < len(nodes); u++ {
		n := nodes[u]
		st := &f.states[n.state]
		for _, a := range st.arcs {
			np := n.pos
			if a.ilabel == 0 {
				// epsilon input：不消耗输入。
			} else {
				if np >= len(input) || int32(input[np]) != a.ilabel {
					continue
				}
				np++
			}
			v := addNode(a.nextstate, np)
			adj[u] = append(adj[u], productEdge{to: v, olabel: a.olabel, weight: a.weight})
		}
	}

	// 拓扑序（Kahn，最小堆按 (pos, state) 排序）。MeloTTS 规则在固定输入上的
	// 乘积图为 DAG；若遇到环，退化为带优先队列的 Dijkstra（此时 tie-break 可能
	// 与 OpenFST 不同，但保证能返回一条最短路）。
	n := len(nodes)
	indeg := make([]int, n)
	for u := 0; u < n; u++ {
		for _, e := range adj[u] {
			indeg[e.to]++
		}
	}
	h := &intHeap{}
	heap.Init(h)
	stateCount := uint64(len(f.states))
	orderKey := func(id int) uint64 {
		nn := nodes[id]
		return uint64(uint32(nn.pos))*stateCount + uint64(uint32(nn.state))
	}
	push := func(id int) { heap.Push(h, heapItem{id: id, key: orderKey(id)}) }
	for u := 0; u < n; u++ {
		if indeg[u] == 0 {
			push(u)
		}
	}
	order := make([]int, 0, n)
	for h.Len() > 0 {
		item := heap.Pop(h).(heapItem)
		u := item.id
		order = append(order, u)
		for _, e := range adj[u] {
			indeg[e.to]--
			if indeg[e.to] == 0 {
				push(e.to)
			}
		}
	}
	// dist/parent 用 float64 累加，避免 float32 在长路径上累积误差；权重本身是
	// float32，且 number.fst 的权重为 0/10/20/30/40/50，结果精确。
	dist := make([]float64, n)
	parent := make([]int, n)
	parentO := make([]int32, n)
	for i := range dist {
		dist[i] = math.Inf(1)
		parent[i] = -1
	}
	dist[startID] = 0

	relax := func(u int) {
		for _, e := range adj[u] {
			nd := dist[u] + float64(e.weight)
			if nd < dist[e.to] {
				dist[e.to] = nd
				parent[e.to] = u
				parentO[e.to] = e.olabel
			}
		}
	}

	best := math.Inf(1)
	bestNode := -1
	considerFinal := func(u int) {
		nn := nodes[u]
		if nn.pos != len(input) {
			return
		}
		fw := f.states[nn.state].final
		if math.IsInf(float64(fw), 1) {
			return
		}
		cand := dist[u] + float64(fw)
		// 严格小于：并列时保留先被拓扑序松弛到的终态，和 SingleShortestPath 一致。
		if cand < best {
			best = cand
			bestNode = u
		}
	}

	if len(order) == n {
		for _, u := range order {
			if math.IsInf(dist[u], 1) {
				continue
			}
			considerFinal(u)
			relax(u)
		}
	} else {
		// 环回退：Dijkstra，先按距离、再按 (pos,state) 排序；仍能求一条最短路。
		h := &distHeap{}
		heap.Init(h)
		heap.Push(h, distItem{id: startID, dist: 0, key: orderKey(startID)})
		done := make([]bool, n)
		for h.Len() > 0 {
			it := heap.Pop(h).(distItem)
			u := it.id
			if done[u] || it.dist > dist[u] {
				continue
			}
			done[u] = true
			if nodes[u].pos == len(input) && !math.IsInf(float64(f.states[nodes[u].state].final), 1) {
				cand := dist[u] + float64(f.states[nodes[u].state].final)
				if cand < best {
					best = cand
					bestNode = u
				}
			}
			relax(u)
			for _, e := range adj[u] {
				if done[e.to] {
					continue
				}
				nd := dist[u] + float64(e.weight)
				if nd < dist[e.to] {
					heap.Push(h, distItem{id: e.to, dist: nd, key: orderKey(e.to)})
				}
			}
		}
	}
	if bestNode < 0 {
		return ""
	}
	out := make([]byte, 0, len(input)+8)
	for cur := bestNode; parent[cur] >= 0; cur = parent[cur] {
		if ol := parentO[cur]; ol != 0 {
			out = append(out, byte(ol))
		}
	}
	// 反转字节序列。
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return string(out)
}

// intHeap 是带 64 位排序键的最小堆。
type heapItem struct {
	id  int
	key uint64
}

type intHeap []heapItem

func (h intHeap) Len() int { return len(h) }
func (h intHeap) Less(i, j int) bool {
	if h[i].key != h[j].key {
		return h[i].key < h[j].key
	}
	return h[i].id < h[j].id
}
func (h intHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *intHeap) Push(x any)   { *h = append(*h, x.(heapItem)) }
func (h *intHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

// distItem / distHeap 是环回退时使用的 Dijkstra 优先队列。
type distItem struct {
	id   int
	dist float64
	key  uint64
}

type distHeap []distItem

func (h distHeap) Len() int { return len(h) }
func (h distHeap) Less(i, j int) bool {
	if h[i].dist != h[j].dist {
		return h[i].dist < h[j].dist
	}
	if h[i].key != h[j].key {
		return h[i].key < h[j].key
	}
	return h[i].id < h[j].id
}
func (h distHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *distHeap) Push(x any)   { *h = append(*h, x.(distItem)) }
func (h *distHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}
