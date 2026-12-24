package ops

import "github.com/Kazuhito00/onnx-purego-interpreter/tensor"

// whereBroadcastCond 填充 Where 的一个常见快速路径：
//   - other 与输出形状完全相同（len(other)==outShape.Size()）；
//   - x/y 中有一侧为标量（Len()==1），标量值由 scalar 传入；
//   - cond 可以是任意可广播到 outShape 的形状。
//
// 若 scalarOnTrue=true：out[i] = cond[ci]!=0 ? scalar : other[i]；
// 若 scalarOnTrue=false：out[i] = cond[ci]!=0 ? other[i] : scalar。
//
// cond 索引通过里程表（odometer）增量维护，避免对每个输出元素调用 2–3 次
// tensor.BroadcastIndex（内含逐维除法/取模）。SenseVoice 自注意力的
// Where(mask [B,1,1,T], scalar, scores [B,H,T,T]) 正属于此形态；结果与通用
// 广播路径逐元素一致（cond 只决定选择，不参与算术）。
func whereBroadcastCond[T tensor.Numeric](out []T, cd []uint8, other []T, condShape, outShape tensor.Shape, scalar T, scalarOnTrue bool) {
	size := outShape.Size()
	if size == 0 {
		return
	}
	rank := outShape.NDim()

	// 把 cond 的步长对齐到 outShape 的维度（左侧补 1；size=1 的维度步长记 0）。
	cstride := make([]int, rank)
	if condShape.NDim() > 0 {
		cs := tensor.Strides(condShape)
		align := rank - condShape.NDim()
		if align < 0 {
			align = 0
		}
		for d := align; d < rank; d++ {
			cc := d - align
			if cc < condShape.NDim() && condShape[cc] != 1 {
				cstride[d] = cs[cc]
			}
		}
	}

	counters := make([]int, rank)
	ci := 0
	if scalarOnTrue {
		for i := 0; i < size; i++ {
			if cd[ci] != 0 {
				out[i] = scalar
			} else {
				out[i] = other[i]
			}
			// 里程表前进：通常只递增最后一维；进位时回退并继续。
			for d := rank - 1; d >= 0; d-- {
				counters[d]++
				ci += cstride[d]
				if counters[d] < outShape[d] {
					break
				}
				counters[d] = 0
				ci -= cstride[d] * outShape[d]
			}
		}
		return
	}
	for i := 0; i < size; i++ {
		if cd[ci] != 0 {
			out[i] = other[i]
		} else {
			out[i] = scalar
		}
		for d := rank - 1; d >= 0; d-- {
			counters[d]++
			ci += cstride[d]
			if counters[d] < outShape[d] {
				break
			}
			counters[d] = 0
			ci -= cstride[d] * outShape[d]
		}
	}
}
