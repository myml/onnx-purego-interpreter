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

const simdPackLimitBytes = 4 << 20

// simdPackPool 复用 B 面板打包缓冲：MatMulInteger 逐层调用时避免每次新分配
// k*n 字节（2 s int8 全模型约 220 MB 临时分配/轮），从而不抬高 VmHWM。
// 每个并发调用独占一个 buffer；调用结束归还；容量不足时扩容。
var simdPackPool = sync.Pool{
	New: func() any {
		b := make([]uint8, 0, 1<<20)
		return &b
	},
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
// B 字节（按 16 列面板预打包为 [panel][k][16] 连续布局），4 行共享该 B 加载。
// 所有中间量在 int32/uint32 中按模 2^32 累加，与参考实现/纯 Go 内核逐位一致。
func matmulIntegerSIMUTry(a, b any, out []int32, m, k, n int, aZP, bZP int32, workers int) bool {
	au, ok := a.(*tensor.Dense[uint8])
	if !ok {
		return false
	}
	bu, ok := b.(*tensor.Dense[uint8])
	if !ok {
		return false
	}
	// 小矩阵/大 B（ctc_lo 12.8MB）/非 16 倍数 N 不做 SIMD：打包开销或越界处理不划算。
	if m < 4 || n < 16 || n%16 != 0 || k == 0 {
		return false
	}
	if int64(m)*int64(k)*int64(n) < int64(1)<<20 {
		return false
	}
	if int64(k)*int64(n) > simdPackLimitBytes {
		return false
	}
	if workers < 1 {
		workers = 1
	}
	ad, bd := au.Data(), bu.Data()
	nPanels := n / 16
	need := nPanels * k * 16
	bufPtr := simdPackPool.Get().(*[]uint8)
	packed := *bufPtr
	if cap(packed) < need {
		packed = make([]uint8, need)
	} else {
		packed = packed[:need]
	}
	defer func() {
		*bufPtr = packed
		simdPackPool.Put(bufPtr)
	}()
	for p := 0; p < nPanels; p++ {
		base := p * k * 16
		col := p * 16
		for kk := 0; kk < k; kk++ {
			copy(packed[base+kk*16:base+kk*16+16], bd[kk*n+col:kk*n+col+16])
		}
	}

	groups := (m + 3) / 4
	// 小 M：按列切块补足任务数（如 2 s M=37 → 10 组/4 worker 尾延迟 ~20%）。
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
		if r1-r0 == 4 {
			matmulIntegerSIMD4Uint8(out[r0*n:r1*n], ad[r0*k:r1*k], packed, k, n, j0, j1, aZP, bZP)
		} else {
			// 尾部不足 4 行：仅算本列块，走纯 Go 单行内核（不重复整行统计）。
			for r := r0; r < r1; r++ {
				matmulIntegerRowCols(out[r*n:(r+1)*n], ad[r*k:(r+1)*k], bd, k, n, j0, j1, aZP, bZP)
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

// matmulIntegerSIMD4Uint8 计算 4 行 × 列 [j0,j1)（j0/j1 为 16 倍数）：
// 每个 16 列面板，4 行共享一次 16 字节 B 加载；ΣAB 用 Uint16 乘后宽化到 2×Uint32x8，
// ΣB 同步累加用于 aZP 修正。A/B 均为原始 uint8。
func matmulIntegerSIMD4Uint8(out []int32, a, packed []uint8, k, n, j0, j1 int, aZP, bZP int32) {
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
	for p := j0 / 16; p*16 < j1; p++ {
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
		j := p * 16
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
