//go:build goexperiment.simd && amd64

package ops

import (
	"simd/archsimd"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// 本文件是 MatMulInteger 的 AVX2（256-bit，Go 1.26 archsimd）uint8 快速路径；
// 仅在 GOEXPERIMENT=simd && amd64 构建生效，默认构建走 matmul_integer_simd_fallback.go
// 的纯 Go 回退（4 行共享 B 内核）。与 fp32 GEMM / TTS SIMD 文件完全隔离。

const (
	// 普通层的 B 全量打包上限（SenseVoice 普通层最大 1 MB：w1/w2 512*2048）；
	// 超过此值的 B（如 ctc_lo 12.8 MB）走按列块流水打包，缓冲 ≤512 KB。
	simdFullPackLimitBytes = 1 << 20
	// 按列块打包时单个 B 列块的上限（缓冲大小）；实际块宽按 k 向下取 16 的倍数。
	simdBlockPackLimitBytes = 512 << 10
)

// simdPackPool 复用 B 面板打包缓冲：MatMulInteger 逐层调用时避免每次新分配
// k*n 字节（2 s int8 全模型约 220 MB 临时分配/轮），从而不抬高 VmHWM。
// 每个并发调用独占一个 buffer；调用结束归还；容量不足时扩容。
// 普通层 ≤1 MB；大 B 按列块流水时只使用 ≤512 KB；不会为 ctc_lo 分配 12.8 MB。
var simdPackPool = sync.Pool{
	New: func() any {
		b := make([]uint8, 0, 1<<20)
		return &b
	},
}

func getSIMDPackBuf(need int) (*[]uint8, []uint8) {
	p := simdPackPool.Get().(*[]uint8)
	b := *p
	if cap(b) < need {
		b = make([]uint8, need)
	} else {
		b = b[:need]
	}
	return p, b
}

func putSIMDPackBuf(p *[]uint8, b []uint8) {
	*p = b
	simdPackPool.Put(p)
}

// matmulIntegerSIMUTry 尝试用 SIMD 计算 uint8 MatMulInteger；不满足条件返回 false，
// 由调用方走纯 Go 内核（结果必须完全一致）。
//
// 采用恒等式（A、B 为原始 uint8，0..255）：
//
//	Σ (A-aZP)(B-bZP) = Σ A*B - bZP*ΣA - aZP*ΣB + K*aZP*bZP
//
// A*B ≤ 255*255 可在 uint16 中精确表示；用 256-bit Uint16x16 乘法 + 宽化到
// Uint32x8 累加（每 16 列 2 个累加器），避免 int16 饱和/溢出。每 k 加载 16 个
// B 字节（按 16 列面板打包为 [panel][k][16] 连续布局），4 行共享该 B 加载。
// 所有中间量在 int32/uint32 中按模 2^32 累加，与参考实现/纯 Go 内核逐位一致。
//
// 普通层（B ≤1 MB）整块打包；ctc_lo 等大 B 按列块（缓冲 ≤512 KB）流水打包，
// 避免 12.8 MB 整块分配；n 非 16 倍数时最后 0..15 列用纯 Go 行内核补齐。
func matmulIntegerSIMUTry(a, b any, out []int32, m, k, n int, aZP, bZP int32, workers int) bool {
	au, ok := a.(*tensor.Dense[uint8])
	if !ok {
		return false
	}
	bu, ok := b.(*tensor.Dense[uint8])
	if !ok {
		return false
	}
	// 小矩阵/短音频不做 SIMD：打包与任务开销不划算。
	if m < 4 || n < 16 || k == 0 {
		return false
	}
	if int64(m)*int64(k)*int64(n) < int64(1)<<20 {
		return false
	}
	if workers < 1 {
		workers = 1
	}
	if int64(k)*int64(n) <= simdFullPackLimitBytes {
		if n%16 != 0 {
			return false // 小 B 且列尾非 16 倍数：纯 Go（模型普通层均 16 倍数）
		}
		return matmulIntegerSIMUint8Full(au, bu, out, m, k, n, aZP, bZP, workers)
	}
	return matmulIntegerSIMUint8Blocked(au, bu, out, m, k, n, aZP, bZP, workers)
}

// matmulIntegerSIMUint8Full：B ≤1 MB，整块打包为 [panel16][k][16]，随后按
// 4 行任务组（小 M 时按 4 列块）并行；不足 4 行的尾部逐行走 1 行 SIMD 内核。
func matmulIntegerSIMUint8Full(au, bu *tensor.Dense[uint8], out []int32, m, k, n int, aZP, bZP int32, workers int) bool {
	ad, bd := au.Data(), bu.Data()
	nPanels := n / 16
	need := nPanels * k * 16
	bufPtr, packed := getSIMDPackBuf(need)
	defer putSIMDPackBuf(bufPtr, packed)
	for p := 0; p < nPanels; p++ {
		base := p * k * 16
		col := p * 16
		for kk := 0; kk < k; kk++ {
			copy(packed[base+kk*16:base+kk*16+16], bd[kk*n+col:kk*n+col+16])
		}
	}

	groups := (m + 3) / 4
	// 小 M：按列切 4 块补足任务数（如 2 s M=37 → 10 组/4 worker 尾延迟 ~20%）。
	blocks := 1
	if groups < workers*4 && n >= 64 {
		blocks = 4
		if maxBlocks := nPanels; blocks > maxBlocks {
			blocks = maxBlocks
		}
	}
	panelsPerBlock := (nPanels + blocks - 1) / blocks
	blockCols := panelsPerBlock * 16
	actualBlocks := (n + blockCols - 1) / blockCols
	tasks := groups * actualBlocks

	task := func(t int) {
		g := t / actualBlocks
		blk := t % actualBlocks
		r0 := g * 4
		r1 := min(r0+4, m)
		j0 := blk * blockCols
		j1 := min(j0+blockCols, n)
		p0 := j0 / 16
		pc := (j1 - j0) / 16
		packedTask := packed[p0*k*16 : (p0+pc)*k*16]
		if r1-r0 == 4 {
			matmulIntegerSIMD4Uint8(out[r0*n:r1*n], ad[r0*k:r1*k], packedTask, k, n, j0, pc, aZP, bZP)
		} else {
			for r := r0; r < r1; r++ {
				matmulIntegerSIMD1Uint8(out[r*n:(r+1)*n], ad[r*k:(r+1)*k], packedTask, k, n, j0, pc, aZP, bZP)
			}
		}
	}
	if workers > 1 && tasks > 1 {
		forEachIndexParallel(tasks, workers, task)
	} else {
		for t := 0; t < tasks; t++ {
			task(t)
		}
	}
	return true
}

// matmulIntegerSIMUint8Blocked：大 B（ctc_lo 12.8 MB）按列块流水：
// 每个块（≤512 KB）打包一次，所有行组任务复用该块（B 块常驻 L2/L3），
// 处理完再打包下一块；缓冲来自 pool，不产生 12.8 MB 分配，HWM 不增加。
// n 不是 16 倍数时，完整 16 列面板走 SIMD，最后 0..15 列按行用纯 Go 补齐。
func matmulIntegerSIMUint8Blocked(au, bu *tensor.Dense[uint8], out []int32, m, k, n int, aZP, bZP int32, workers int) bool {
	ad, bd := au.Data(), bu.Data()
	simdN := n - n%16
	if simdN == 0 {
		return false
	}
	maxCols := (simdBlockPackLimitBytes / k) / 16 * 16
	if maxCols < 16 {
		return false // k 过大，单块放不下一个 16 列面板
	}
	blockCols := maxCols
	if blockCols > simdN {
		blockCols = simdN
	}
	need := k * blockCols // ≤512 KB
	bufPtr, packed := getSIMDPackBuf(need)
	defer putSIMDPackBuf(bufPtr, packed)

	groups := (m + 3) / 4
	for blockStart := 0; blockStart < simdN; blockStart += blockCols {
		end := blockStart + blockCols
		if end > simdN {
			end = simdN
		}
		panels := (end - blockStart) / 16
		// 打包本列的 B 块：[panel][k][16]；只写本块需要的 panels*k*16 字节。
		for p := 0; p < panels; p++ {
			base := p * k * 16
			col := blockStart + p*16
			for kk := 0; kk < k; kk++ {
				copy(packed[base+kk*16:base+kk*16+16], bd[kk*n+col:kk*n+col+16])
			}
		}
		bs, pc := blockStart, panels
		task := func(g int) {
			r0 := g * 4
			r1 := min(r0+4, m)
			if r1-r0 == 4 {
				matmulIntegerSIMD4Uint8(out[r0*n:r1*n], ad[r0*k:r1*k], packed, k, n, bs, pc, aZP, bZP)
			} else {
				for r := r0; r < r1; r++ {
					matmulIntegerSIMD1Uint8(out[r*n:(r+1)*n], ad[r*k:(r+1)*k], packed, k, n, bs, pc, aZP, bZP)
				}
			}
		}
		if workers > 1 && groups > 1 {
			forEachIndexParallel(groups, workers, task)
		} else {
			for g := 0; g < groups; g++ {
				task(g)
			}
		}
	}

	// 末尾 0..15 列（ctc_lo: 15 列）纯 Go 按行补齐；每行只算这些列，结果与参考一致。
	if tailN := n - simdN; tailN > 0 {
		rowTask := func(r int) {
			matmulIntegerRowCols(out[r*n:(r+1)*n], ad[r*k:(r+1)*k], bd, k, n, simdN, n, aZP, bZP)
		}
		if workers > 1 && m > 1 {
			forEachIndexParallel(m, workers, rowTask)
		} else {
			for r := 0; r < m; r++ {
				rowTask(r)
			}
		}
	}
	return true
}

// matmulIntegerSIMD4Uint8 计算 4 行 × [colBase, colBase+panels*16)：
// 每个 16 列面板，4 行共享一次 16 字节 B 加载；ΣAB 用 Uint16 乘后宽化到 2×Uint32x8，
// ΣB 同步累加用于 aZP 修正。a 为 4 行连续切片（len 4*k）；out 为 4 行（len 4*n）；
// packed 从本任务第一个面板开始（[panel][k][16]）。A/B 均为原始 uint8。
func matmulIntegerSIMD4Uint8(out []int32, a, packed []uint8, k, n, colBase, panels int, aZP, bZP int32) {
	a0 := a[0:k]
	a1 := a[k : 2*k]
	a2 := a[2*k : 3*k]
	a3 := a[3*k : 4*k]
	var s0, s1, s2, s3 int32
	for kk := 0; kk < k; kk++ {
		s0 += int32(a0[kk])
		s1 += int32(a1[kk])
		s2 += int32(a2[kk])
		s3 += int32(a3[kk])
	}
	c0 := bZP*s0 - int32(k)*aZP*bZP
	c1 := bZP*s1 - int32(k)*aZP*bZP
	c2 := bZP*s2 - int32(k)*aZP*bZP
	c3 := bZP*s3 - int32(k)*aZP*bZP
	zero := archsimd.BroadcastUint32x8(0)
	for p := 0; p < panels; p++ {
		base := p * k * 16
		alo0, ahi0 := zero, zero
		alo1, ahi1 := zero, zero
		alo2, ahi2 := zero, zero
		alo3, ahi3 := zero, zero
		blo, bhi := zero, zero
		for kk := 0; kk < k; kk++ {
			bv := archsimd.LoadUint8x16Slice(packed[base+kk*16 : base+kk*16+16]).ExtendToUint16()
			blo = blo.Add(bv.GetLo().ExtendToUint32())
			bhi = bhi.Add(bv.GetHi().ExtendToUint32())

			p0 := bv.Mul(archsimd.BroadcastUint16x16(uint16(a0[kk])))
			alo0 = alo0.Add(p0.GetLo().ExtendToUint32())
			ahi0 = ahi0.Add(p0.GetHi().ExtendToUint32())
			p1 := bv.Mul(archsimd.BroadcastUint16x16(uint16(a1[kk])))
			alo1 = alo1.Add(p1.GetLo().ExtendToUint32())
			ahi1 = ahi1.Add(p1.GetHi().ExtendToUint32())
			p2 := bv.Mul(archsimd.BroadcastUint16x16(uint16(a2[kk])))
			alo2 = alo2.Add(p2.GetLo().ExtendToUint32())
			ahi2 = ahi2.Add(p2.GetHi().ExtendToUint32())
			p3 := bv.Mul(archsimd.BroadcastUint16x16(uint16(a3[kk])))
			alo3 = alo3.Add(p3.GetLo().ExtendToUint32())
			ahi3 = ahi3.Add(p3.GetHi().ExtendToUint32())
		}
		var bs [16]uint32
		blo.StoreSlice(bs[0:8])
		bhi.StoreSlice(bs[8:16])
		j := colBase + p*16
		// 先写 ΣAB，再逐元素减去 bZP*ΣA 与 aZP*ΣB（含常数项）修正。
		alo0.AsInt32x8().StoreSlice(out[0*n+j : 0*n+j+8])
		ahi0.AsInt32x8().StoreSlice(out[0*n+j+8 : 0*n+j+16])
		alo1.AsInt32x8().StoreSlice(out[1*n+j : 1*n+j+8])
		ahi1.AsInt32x8().StoreSlice(out[1*n+j+8 : 1*n+j+16])
		alo2.AsInt32x8().StoreSlice(out[2*n+j : 2*n+j+8])
		ahi2.AsInt32x8().StoreSlice(out[2*n+j+8 : 2*n+j+16])
		alo3.AsInt32x8().StoreSlice(out[3*n+j : 3*n+j+8])
		ahi3.AsInt32x8().StoreSlice(out[3*n+j+8 : 3*n+j+16])
		o0 := out[0*n+j : 0*n+j+16]
		o1 := out[1*n+j : 1*n+j+16]
		o2 := out[2*n+j : 2*n+j+16]
		o3 := out[3*n+j : 3*n+j+16]
		for t := 0; t < 16; t++ {
			bc := aZP * int32(bs[t])
			o0[t] = o0[t] - c0 - bc
			o1[t] = o1[t] - c1 - bc
			o2[t] = o2[t] - c2 - bc
			o3[t] = o3[t] - c3 - bc
		}
	}
}

// matmulIntegerSIMD1Uint8 计算 1 行 × [colBase, colBase+panels*16)（尾部 1/2/3 行逐行使用）。
// 与 4 行内核相同的 ΣAB 恒等式与 B 面板布局；out 为单行切片（len n）。
func matmulIntegerSIMD1Uint8(out []int32, a, packed []uint8, k, n, colBase, panels int, aZP, bZP int32) {
	a0 := a[:k]
	var s0 int32
	for kk := 0; kk < k; kk++ {
		s0 += int32(a0[kk])
	}
	c0 := bZP*s0 - int32(k)*aZP*bZP
	zero := archsimd.BroadcastUint32x8(0)
	for p := 0; p < panels; p++ {
		base := p * k * 16
		alo, ahi := zero, zero
		blo, bhi := zero, zero
		for kk := 0; kk < k; kk++ {
			bv := archsimd.LoadUint8x16Slice(packed[base+kk*16 : base+kk*16+16]).ExtendToUint16()
			blo = blo.Add(bv.GetLo().ExtendToUint32())
			bhi = bhi.Add(bv.GetHi().ExtendToUint32())
			pv := bv.Mul(archsimd.BroadcastUint16x16(uint16(a0[kk])))
			alo = alo.Add(pv.GetLo().ExtendToUint32())
			ahi = ahi.Add(pv.GetHi().ExtendToUint32())
		}
		var bs [16]uint32
		blo.StoreSlice(bs[0:8])
		bhi.StoreSlice(bs[8:16])
		j := colBase + p*16
		alo.AsInt32x8().StoreSlice(out[j : j+8])
		ahi.AsInt32x8().StoreSlice(out[j+8 : j+16])
		o := out[j : j+16]
		for t := 0; t < 16; t++ {
			o[t] = o[t] - c0 - aZP*int32(bs[t])
		}
	}
}
