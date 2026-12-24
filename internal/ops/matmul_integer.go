package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// opMatMulInteger 实现 ONNX MatMulInteger（opset 10+）。
// 输入为 uint8/int8，先减去可选的逐张量零点，再做矩阵乘法，输出 int32。
// 当前实现覆盖目标 SenseVoice INT8 模型所需的“N-D A × 2D B + 标量零点”形式；
// 更一般的 N-D B 广播和逐通道零点在后续 opset 完整性工作中补齐。
//
// 这是无配置直调入口（测试/外部单测）；通过 RegisterAll 注册的算子走
// makeMatMulInteger(kc)，可遵循 KernelConfig 的 UseParallelOps/MaxThreads。
func opMatMulInteger(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	return opMatMulIntegerWithConfig(node, inputs, nil)
}

// makeMatMulInteger 返回带 KernelConfig 的 MatMulInteger 实现（与 makeMatMul 同模式）。
func makeMatMulInteger(kc *KernelConfig) OpFunc {
	return func(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
		return opMatMulIntegerWithConfig(node, inputs, kc)
	}
}

func opMatMulIntegerWithConfig(node *ir.Node, inputs []tensor.Tensor, kc *KernelConfig) ([]tensor.Tensor, error) {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return nil, fmt.Errorf("MatMulInteger: expects at least A and B")
	}
	aZP, err := matmulIntegerZeroPoint(inputs, 2, "A")
	if err != nil {
		return nil, err
	}
	bZP, err := matmulIntegerZeroPoint(inputs, 3, "B")
	if err != nil {
		return nil, err
	}
	// kc 为 nil 时按默认配置（GOMAXPROCS 并发，阈值以下自动串行）。
	workers := kc.ParallelOpsWorkers()

	switch a := inputs[0].(type) {
	case *tensor.Dense[uint8]:
		b, ok := inputs[1].(*tensor.Dense[uint8])
		if !ok {
			return nil, fmt.Errorf("MatMulInteger: mixed input types %T and %T", inputs[0], inputs[1])
		}
		return matmulIntegerDense(a, b, aZP, bZP, workers)
	case *tensor.Dense[int8]:
		b, ok := inputs[1].(*tensor.Dense[int8])
		if !ok {
			return nil, fmt.Errorf("MatMulInteger: mixed input types %T and %T", inputs[0], inputs[1])
		}
		return matmulIntegerDense(a, b, aZP, bZP, workers)
	default:
		return nil, fmt.Errorf("MatMulInteger: unsupported input type %T", inputs[0])
	}
}

// matmulIntegerZeroPoint 读取第 idx 个输入中的可选零点。
// 目标模型使用标量零点；非标量零点以后可扩展为逐行/逐列语义。
func matmulIntegerZeroPoint(inputs []tensor.Tensor, idx int, name string) (int64, error) {
	if len(inputs) <= idx || inputs[idx] == nil {
		return 0, nil
	}
	switch z := inputs[idx].(type) {
	case *tensor.Dense[uint8]:
		if z.Len() != 1 {
			return 0, fmt.Errorf("MatMulInteger: %s zero point must be scalar, got %v", name, z.Shape())
		}
		return int64(z.Data()[0]), nil
	case *tensor.Dense[int8]:
		if z.Len() != 1 {
			return 0, fmt.Errorf("MatMulInteger: %s zero point must be scalar, got %v", name, z.Shape())
		}
		return int64(z.Data()[0]), nil
	default:
		return 0, fmt.Errorf("MatMulInteger: unsupported %s zero point type %T", name, inputs[idx])
	}
}

// matmulIntegerDense 执行整数矩阵乘法：A 的最后两维/更多维与 2-D B 相乘。
// A 形状为 [..., M, K]，B 形状为 [K, N]，输出形状为 [..., M, N]，类型 int32。
//
// 性能要点（针对 SenseVoice INT8：uint8 A/B、标量零点，K=512/2048、N=512..25055、M≈T）：
//   - 全程 int32 累加（与原实现的 int64 中间量再转 int32 结果按模 2^32 等价）；
//     每项 a*b ≤ 255*255 不会溢出 int32，输出 int32 语义与参考一致。
//   - 用 (A-aZP)*(B-bZP) = A*B - bZP*ΣA 的展开：内层只做 uint8→int32 与乘加，
//     不再对每个 B 元素减 bZP；行尾统一减去 bZP*sum(A-aZP)（每行 N 次减法，摊薄）。
//   - 4 行一组共享 B 行加载（k-outer/col-inner；组内一次 B 加载服务 4 行），
//     行内 4 路展开；不做额外 B 复制/打包，峰值内存与原实现相同。
//   - 按 4 行任务组并行（m*k*n >= 1M MAC 且 workers>1；每个 worker 写独立输出行，
//     不共享可变状态）；结果与串行逐位一致（每行内累加顺序不变）。
//   - 小矩阵/短音频串行，避免 goroutine 启动开销；m<4 时退化为单行内核。
func matmulIntegerDense[T ~uint8 | ~int8](a, b *tensor.Dense[T], aZP, bZP int64, workers int) ([]tensor.Tensor, error) {
	as, bs := a.Shape(), b.Shape()
	if as.NDim() < 2 {
		return nil, fmt.Errorf("MatMulInteger: A must have rank >= 2, got %v", as)
	}
	if bs.NDim() != 2 {
		return nil, fmt.Errorf("MatMulInteger: B must be 2-D in current implementation, got %v", bs)
	}
	k := as[as.NDim()-1]
	n := bs[1]
	if bs[0] != k {
		return nil, fmt.Errorf("MatMulInteger: inner dimension mismatch: A %v vs B %v", as, bs)
	}
	m := 1
	for _, d := range as[:as.NDim()-1] {
		m *= d
	}
	if k < 0 || n < 0 || m < 0 {
		return nil, fmt.Errorf("MatMulInteger: invalid shapes A=%v B=%v", as, bs)
	}

	// 输出形状 = A 去掉最后一维，再拼接 B 的最后一维。
	outShape := make(tensor.Shape, len(as))
	copy(outShape, as)
	outShape[len(outShape)-1] = n

	if k == 0 || n == 0 || m == 0 {
		return []tensor.Tensor{tensor.NewDense[int32](outShape, make([]int32, m*n))}, nil
	}

	out := make([]int32, m*n)
	ad, bd := a.Data(), b.Data()
	aZP32, bZP32 := int32(aZP), int32(bZP)

	// SIMD（uint8，仅 GOEXPERIMENT=simd 构建；见 matmul_integer_simd_*.go）优先。
	// 默认构建/非 uint8/大 B（如 ctc_lo 12.8MB，跳过打包）返回 false，走下面纯 Go 路径。
	if matmulIntegerSIMUTry(any(a), any(b), out, m, k, n, aZP32, bZP32, workers) {
		return []tensor.Tensor{tensor.NewDense[int32](outShape, out)}, nil
	}

	// 并行阈值：总 MAC 数；小矩阵/短音频（M 小）串行，避免 goroutine 开销。
	const parallelMinWork = int64(1) << 20
	work := int64(m) * int64(k) * int64(n)
	parallel := workers > 1 && m > 1 && work >= parallelMinWork
	if m >= 4 {
		groups := (m + 3) / 4
		if parallel {
			// 小 M 时按列切块以平衡 worker（如 2 s：M=37 → 10 个 4 行组，4 worker 会有
			// ~20% 尾延迟；切成 4 列块 → 40 个任务）；大 M（13.6 s：M=231 → 58 组）
			// 保持整行任务，避免任务调度开销。
			blocks := 1
			if groups < workers*4 && n >= 64 {
				blocks = 4
				if maxBlocks := n / 64; blocks > maxBlocks {
					blocks = maxBlocks
				}
			}
			if blocks == 1 {
				forEachIndexParallel(groups, workers, func(g int) {
					r0 := g * 4
					r1 := min(r0+4, m)
					matmulIntegerRows4(out[r0*n:r1*n], ad[r0*k:r1*k], bd, r1-r0, k, n, aZP32, bZP32)
				})
			} else {
				blockCols := (n + blocks - 1) / blocks
				actualBlocks := (n + blockCols - 1) / blockCols
				tasks := groups * actualBlocks
				forEachIndexParallel(tasks, workers, func(t int) {
					g := t / actualBlocks
					blk := t % actualBlocks
					r0 := g * 4
					r1 := min(r0+4, m)
					j0 := blk * blockCols
					j1 := min(j0+blockCols, n)
					if r1-r0 == 4 {
						matmulIntegerRows4Cols(out[r0*n:r1*n], ad[r0*k:r1*k], bd, r1-r0, k, n, j0, j1, aZP32, bZP32)
					} else {
						for r := r0; r < r1; r++ {
							matmulIntegerRowCols(out[r*n:(r+1)*n], ad[r*k:(r+1)*k], bd, k, n, j0, j1, aZP32, bZP32)
						}
					}
				})
			}
		} else {
			matmulIntegerRows4(out, ad, bd, m, k, n, aZP32, bZP32)
		}
	} else if parallel { // m 1..3：按行并行
		forEachIndexParallel(m, workers, func(row int) {
			matmulIntegerRow(out[row*n:(row+1)*n], ad[row*k:(row+1)*k], bd, k, n, aZP32, bZP32)
		})
	} else {
		matmulIntegerRows4(out, ad, bd, m, k, n, aZP32, bZP32)
	}
	return []tensor.Tensor{tensor.NewDense[int32](outShape, out)}, nil
}

// matmulIntegerRows4 处理 m 行：每 4 行一组共享 B 行加载，行尾统一做 bZP 修正；
// 不足 4 行的尾部走 matmulIntegerRow。每个输出元素仍按 k 顺序累加，与逐项参考
// 实现/旧实现按模 2^32 完全一致。等价于 matmulIntegerRows4Cols(..., 0, n)。
func matmulIntegerRows4[T ~uint8 | ~int8](out []int32, a, bd []T, m, k, n int, aZP, bZP int32) {
	matmulIntegerRows4Cols(out, a, bd, m, k, n, 0, n, aZP, bZP)
}

// matmulIntegerRows4Cols 是 4 行共享 B 内核的列区间版本：仅写输出列 [j0,j1)。
// out 仍为 m 行完整 stride（n），a 为 m 行完整 stride（k）；用于小 M 列切块平衡任务。
func matmulIntegerRows4Cols[T ~uint8 | ~int8](out []int32, a, bd []T, m, k, n, j0, j1 int, aZP, bZP int32) {
	row := 0
	for ; row+3 < m; row += 4 {
		o0 := out[row*n : (row+1)*n : (row+1)*n]
		o1 := out[(row+1)*n : (row+2)*n : (row+2)*n]
		o2 := out[(row+2)*n : (row+3)*n : (row+3)*n]
		o3 := out[(row+3)*n : (row+4)*n : (row+4)*n]
		a0 := a[row*k : (row+1)*k : (row+1)*k]
		a1 := a[(row+1)*k : (row+2)*k : (row+2)*k]
		a2 := a[(row+2)*k : (row+3)*k : (row+3)*k]
		a3 := a[(row+3)*k : (row+4)*k : (row+4)*k]

		var s0, s1, s2, s3 int32 // 各行 Σ(A-aZP)，用于行尾减 bZP*ΣA
		for kk := 0; kk < k; kk++ {
			v0 := int32(a0[kk]) - aZP
			v1 := int32(a1[kk]) - aZP
			v2 := int32(a2[kk]) - aZP
			v3 := int32(a3[kk]) - aZP
			if v0 == 0 && v1 == 0 && v2 == 0 && v3 == 0 {
				continue
			}
			s0 += v0
			s1 += v1
			s2 += v2
			s3 += v3
			br := bd[kk*n : kk*n+n : kk*n+n]
			j := j0
			for ; j+3 < j1; j += 4 {
				bb0 := int32(br[j])
				bb1 := int32(br[j+1])
				bb2 := int32(br[j+2])
				bb3 := int32(br[j+3])
				o0[j] += v0 * bb0
				o1[j] += v1 * bb0
				o2[j] += v2 * bb0
				o3[j] += v3 * bb0
				o0[j+1] += v0 * bb1
				o1[j+1] += v1 * bb1
				o2[j+1] += v2 * bb1
				o3[j+1] += v3 * bb1
				o0[j+2] += v0 * bb2
				o1[j+2] += v1 * bb2
				o2[j+2] += v2 * bb2
				o3[j+2] += v3 * bb2
				o0[j+3] += v0 * bb3
				o1[j+3] += v1 * bb3
				o2[j+3] += v2 * bb3
				o3[j+3] += v3 * bb3
			}
			for ; j < j1; j++ {
				bb := int32(br[j])
				o0[j] += v0 * bb
				o1[j] += v1 * bb
				o2[j] += v2 * bb
				o3[j] += v3 * bb
			}
		}
		if bZP != 0 {
			c0, c1, c2, c3 := bZP*s0, bZP*s1, bZP*s2, bZP*s3
			for j := j0; j < j1; j++ {
				o0[j] -= c0
				o1[j] -= c1
				o2[j] -= c2
				o3[j] -= c3
			}
		}
	}
	for ; row < m; row++ {
		matmulIntegerRowCols(out[row*n:(row+1)*n], a[row*k:(row+1)*k], bd, k, n, j0, j1, aZP, bZP)
	}
}

// matmulIntegerRow 计算一个输出行的全部列：outRow[j] = Σ_k (aRow[k]-aZP)*(bd[k*n+j]-bZP)。
// 调用方保证 outRow 已清零且 len(outRow)==n、len(aRow)==k、len(bd)>=k*n。
func matmulIntegerRow[T ~uint8 | ~int8](outRow []int32, aRow, bd []T, k, n int, aZP, bZP int32) {
	matmulIntegerRowCols(outRow, aRow, bd, k, n, 0, n, aZP, bZP)
}

// matmulIntegerRowCols 是单行内核的列区间版本：仅计算输出列 [j0,j1)。
// outRow 为完整行（len n），调用方保证 [j0,j1) 已清零。
func matmulIntegerRowCols[T ~uint8 | ~int8](outRow []int32, aRow, bd []T, k, n, j0, j1 int, aZP, bZP int32) {
	out := outRow[j0:j1]
	width := j1 - j0
	var sumAV int32
	for kk := 0; kk < k; kk++ {
		av := int32(aRow[kk]) - aZP
		if av == 0 {
			continue
		}
		sumAV += av
		bRow := bd[kk*n+j0 : kk*n+j1]
		j := 0
		for ; j+7 < width; j += 8 {
			b0 := int32(bRow[j])
			b1 := int32(bRow[j+1])
			b2 := int32(bRow[j+2])
			b3 := int32(bRow[j+3])
			b4 := int32(bRow[j+4])
			b5 := int32(bRow[j+5])
			b6 := int32(bRow[j+6])
			b7 := int32(bRow[j+7])
			out[j] += av * b0
			out[j+1] += av * b1
			out[j+2] += av * b2
			out[j+3] += av * b3
			out[j+4] += av * b4
			out[j+5] += av * b5
			out[j+6] += av * b6
			out[j+7] += av * b7
		}
		for ; j < width; j++ {
			out[j] += av * int32(bRow[j])
		}
	}
	if bZP != 0 {
		corr := bZP * sumAV
		for j := range out {
			out[j] -= corr
		}
	}
}
