//go:build goexperiment.simd && amd64

package ops

import (
	"sync"

	"simd/archsimd"
)

// 本文件是 internal/ops/gemm_f32.go 中 float32 tiled GEMM 的 SIMD 版本。
// 仅使用 256-bit 的 Float32x8（AVX2+FMA；不使用 Float32x16/AVX-512）。
// 分块、packing、列并行与余数处理与标量版 gemmF32TiledCols 保持一致；满 16 列
// 使用 4x16/2x16/1x16 微内核（4 行 × 16 列 = 8 个 YMM 累加器，单个 A 广播
// 复用于 2 个 B 向量，Broadcast/FMA 比 4x8 减半），16 列的余数依次回退
// 4x8/2x8/1x8、4x4 与标量 MxN 微内核。实测 4x16 > 4x8 > 8x8/4x24
// （8x8/4x24 受 YMM 寄存器压力/广播次数影响反而更慢）。
//
// 该文件只在 GOEXPERIMENT=simd && amd64 构建中编译；默认构建使用
// gemm_f32_simd_fallback.go 的同名 Auto 包装，行为与原先完全一致。

// microKernel4x16SIMD: C[4x16] += A[4xK] * B[Kx16]。
// 4 行 × 16 列 = 8 个 Float32x8 累加器；每个 k 步长只广播 4 个 A 元素，
// 同一广播值对 2 个 B 向量各做一次 FMA，使 Broadcast 次数相对 4x8 减半。
// 调用方保证 j+15 < jHi；kLen 可任意（含余数）。
// （8x8 与 4x24 微内核已在本地微基准对比：同 K 下均慢于 4x16。）
func microKernel4x16SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	o1 := o0 + ldc
	o2 := o1 + ldc
	o3 := o2 + ldc

	c00 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	c01 := archsimd.LoadFloat32x8Slice(C[o0+8 : o0+16 : o0+16])
	c10 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])
	c11 := archsimd.LoadFloat32x8Slice(C[o1+8 : o1+16 : o1+16])
	c20 := archsimd.LoadFloat32x8Slice(C[o2 : o2+8 : o2+8])
	c21 := archsimd.LoadFloat32x8Slice(C[o2+8 : o2+16 : o2+16])
	c30 := archsimd.LoadFloat32x8Slice(C[o3 : o3+8 : o3+8])
	c31 := archsimd.LoadFloat32x8Slice(C[o3+8 : o3+16 : o3+16])

	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE
	a2 := A[(i+2)*lda+k0 : (i+2)*lda+k0+kLen : (i+2)*lda+k0+kLen] // BCE
	a3 := A[(i+3)*lda+k0 : (i+3)*lda+k0+kLen : (i+3)*lda+k0+kLen] // BCE

	bIdx := k0*ldb + j
	k := 0
	for ; k+1 < kLen; k += 2 {
		b0 := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		b1 := archsimd.LoadFloat32x8Slice(B[bIdx+8 : bIdx+16 : bIdx+16])
		av := archsimd.BroadcastFloat32x8(a0[k])
		c00 = av.MulAdd(b0, c00)
		c01 = av.MulAdd(b1, c01)
		av = archsimd.BroadcastFloat32x8(a1[k])
		c10 = av.MulAdd(b0, c10)
		c11 = av.MulAdd(b1, c11)
		av = archsimd.BroadcastFloat32x8(a2[k])
		c20 = av.MulAdd(b0, c20)
		c21 = av.MulAdd(b1, c21)
		av = archsimd.BroadcastFloat32x8(a3[k])
		c30 = av.MulAdd(b0, c30)
		c31 = av.MulAdd(b1, c31)
		bIdx += ldb

		b0 = archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		b1 = archsimd.LoadFloat32x8Slice(B[bIdx+8 : bIdx+16 : bIdx+16])
		av = archsimd.BroadcastFloat32x8(a0[k+1])
		c00 = av.MulAdd(b0, c00)
		c01 = av.MulAdd(b1, c01)
		av = archsimd.BroadcastFloat32x8(a1[k+1])
		c10 = av.MulAdd(b0, c10)
		c11 = av.MulAdd(b1, c11)
		av = archsimd.BroadcastFloat32x8(a2[k+1])
		c20 = av.MulAdd(b0, c20)
		c21 = av.MulAdd(b1, c21)
		av = archsimd.BroadcastFloat32x8(a3[k+1])
		c30 = av.MulAdd(b0, c30)
		c31 = av.MulAdd(b1, c31)
		bIdx += ldb
	}
	for ; k < kLen; k++ {
		b0 := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		b1 := archsimd.LoadFloat32x8Slice(B[bIdx+8 : bIdx+16 : bIdx+16])
		av := archsimd.BroadcastFloat32x8(a0[k])
		c00 = av.MulAdd(b0, c00)
		c01 = av.MulAdd(b1, c01)
		av = archsimd.BroadcastFloat32x8(a1[k])
		c10 = av.MulAdd(b0, c10)
		c11 = av.MulAdd(b1, c11)
		av = archsimd.BroadcastFloat32x8(a2[k])
		c20 = av.MulAdd(b0, c20)
		c21 = av.MulAdd(b1, c21)
		av = archsimd.BroadcastFloat32x8(a3[k])
		c30 = av.MulAdd(b0, c30)
		c31 = av.MulAdd(b1, c31)
		bIdx += ldb
	}
	c00.StoreSlice(C[o0 : o0+8 : o0+8])
	c01.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c10.StoreSlice(C[o1 : o1+8 : o1+8])
	c11.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c20.StoreSlice(C[o2 : o2+8 : o2+8])
	c21.StoreSlice(C[o2+8 : o2+16 : o2+16])
	c30.StoreSlice(C[o3 : o3+8 : o3+8])
	c31.StoreSlice(C[o3+8 : o3+16 : o3+16])
}

// microKernel2x16SIMD: C[2x16] += A[2xK] * B[Kx16]（行余数 2）。
func microKernel2x16SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	o1 := o0 + ldc
	c00 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	c01 := archsimd.LoadFloat32x8Slice(C[o0+8 : o0+16 : o0+16])
	c10 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])
	c11 := archsimd.LoadFloat32x8Slice(C[o1+8 : o1+16 : o1+16])
	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE

	bIdx := k0*ldb + j
	for k := 0; k < kLen; k++ {
		b0 := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		b1 := archsimd.LoadFloat32x8Slice(B[bIdx+8 : bIdx+16 : bIdx+16])
		av := archsimd.BroadcastFloat32x8(a0[k])
		c00 = av.MulAdd(b0, c00)
		c01 = av.MulAdd(b1, c01)
		av = archsimd.BroadcastFloat32x8(a1[k])
		c10 = av.MulAdd(b0, c10)
		c11 = av.MulAdd(b1, c11)
		bIdx += ldb
	}
	c00.StoreSlice(C[o0 : o0+8 : o0+8])
	c01.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c10.StoreSlice(C[o1 : o1+8 : o1+8])
	c11.StoreSlice(C[o1+8 : o1+16 : o1+16])
}

// microKernel1x16SIMD: C[1x16] += A[1xK] * B[Kx16]（行余数 1 / decode）。
func microKernel1x16SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	c1 := archsimd.LoadFloat32x8Slice(C[o0+8 : o0+16 : o0+16])
	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen] // BCE

	bIdx := k0*ldb + j
	for k := 0; k < kLen; k++ {
		b0 := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		b1 := archsimd.LoadFloat32x8Slice(B[bIdx+8 : bIdx+16 : bIdx+16])
		av := archsimd.BroadcastFloat32x8(a0[k])
		c0 = av.MulAdd(b0, c0)
		c1 = av.MulAdd(b1, c1)
		bIdx += ldb
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
}

// microKernel4x8SIMD: C[4x8] += A[4xK] * B[Kx8]。
// 使用 4 个 Float32x8 累加器；每个 k 步长广播 4 个 A 元素并对同一 B 向量做 FMA。
// 调用方保证 j+7 < jHi（B/C 至少有连续 8 列），kLen 可任意（含余数）。
func microKernel4x8SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	o1 := o0 + ldc
	c1 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])
	o2 := o1 + ldc
	c2 := archsimd.LoadFloat32x8Slice(C[o2 : o2+8 : o2+8])
	o3 := o2 + ldc
	c3 := archsimd.LoadFloat32x8Slice(C[o3 : o3+8 : o3+8])

	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE
	a2 := A[(i+2)*lda+k0 : (i+2)*lda+k0+kLen : (i+2)*lda+k0+kLen] // BCE
	a3 := A[(i+3)*lda+k0 : (i+3)*lda+k0+kLen : (i+3)*lda+k0+kLen] // BCE

	bIdx := k0*ldb + j
	k := 0
	for ; k+3 < kLen; k += 4 {
		b := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k]).MulAdd(b, c3)
		bIdx += ldb

		b = archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k+1]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k+1]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k+1]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k+1]).MulAdd(b, c3)
		bIdx += ldb

		b = archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k+2]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k+2]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k+2]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k+2]).MulAdd(b, c3)
		bIdx += ldb

		b = archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k+3]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k+3]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k+3]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k+3]).MulAdd(b, c3)
		bIdx += ldb
	}
	for ; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k]).MulAdd(b, c3)
		bIdx += ldb
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
}

// microKernel2x8SIMD: C[2x8] += A[2xK] * B[Kx8]（2 个 Float32x8 累加器）。
func microKernel2x8SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	o1 := o0 + ldc
	c1 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])

	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE

	bIdx := k0*ldb + j
	for k := 0; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k]).MulAdd(b, c1)
		bIdx += ldb
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
}

// microKernel1x8SIMD: C[1x8] += A[1xK] * B[Kx8]（1 个 Float32x8 累加器）。
// 主要用于 M 的余数行、M=1 的 decode，以及 gemmF32Simple 的行级向量化。
func microKernel1x8SIMD(A, B, C []float32, i, j, k0, kLen, lda, ldb, ldc int) {
	o0 := i*ldc + j
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen] // BCE
	bIdx := k0*ldb + j
	for k := 0; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(B[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		bIdx += ldb
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
}

// gemmF32SimpleSIMD 是 gemmF32Simple 的 SIMD 版：按行、每 8 列做 1x8 向量化，
// 列尾仍用标量循环。用于 M*K+K*N <= 32Ki 的小 GEMM。
func gemmF32SimpleSIMD(A, B, C []float32, M, N, K int) {
	for i := 0; i < M; i++ {
		j := 0
		for ; j+15 < N; j += 16 {
			microKernel1x16SIMD(A, B, C, i, j, 0, K, K, N, N)
		}
		for ; j+7 < N; j += 8 {
			microKernel1x8SIMD(A, B, C, i, j, 0, K, K, N, N)
		}
		if j < N {
			cRow := C[i*N+j : i*N+N : i*N+N] // BCE
			for k := 0; k < K; k++ {
				aik := A[i*K+k]
				if aik == 0 {
					continue
				}
				bRow := B[k*N+j : k*N+N : k*N+N] // BCE
				for jj := 0; jj < len(cRow); jj++ {
					cRow[jj] += aik * bRow[jj]
				}
			}
		}
	}
}

// gemmF32SIMD 与 gemmF32 选择相同的 tiled/simple 分支，仅内核换成 SIMD。
func gemmF32SIMD(A, B, C []float32, M, N, K int) {
	if M*K+K*N > 32*1024 {
		gemmF32TiledSIMD(A, B, C, M, N, K)
	} else {
		gemmF32SimpleSIMD(A, B, C, M, N, K)
	}
}

func gemmF32TiledSIMD(A, B, C []float32, M, N, K int) {
	gemmF32TiledColsSIMD(A, B, C, M, N, K, 0, N)
}

// gemmF32TiledColsSIMD 与标量 gemmF32TiledCols 使用完全相同的分块、B 面板
// 打包与列范围语义；两者仅在满 8 列微内核（4x8/2x8/1x8）上不同，4x4 与
// 1..3 列余数仍调用标量 microKernel4x4 / microKernelMxN。
func gemmF32TiledColsSIMD(A, B, C []float32, M, N, K, jFrom, jTo int) {
	usePack := N > nc && M >= 128
	var panel []float32
	if usePack {
		panel = getFloat32Scratch(kc * nc)
		defer putFloat32Scratch(panel)
	}
	for j0 := jFrom; j0 < jTo; j0 += nc {
		jEnd := min(j0+nc, jTo)
		for k0 := 0; k0 < K; k0 += kc {
			kEnd := min(k0+kc, K)
			kLen := kEnd - k0

			// 打包时把 A/B/C 的坐标切换为面板坐标（与标量版一致）
			aM, bM, cM := A, B, C
			jLo, jHi, kOff, ldb := j0, jEnd, k0, N
			if usePack {
				jLen := jEnd - j0
				for k := 0; k < kLen; k++ {
					src := (k0+k)*N + j0
					copy(panel[k*jLen:(k+1)*jLen], B[src:src+jLen])
				}
				aM, bM, cM = A[k0:], panel, C[j0:]
				jLo, jHi, kOff, ldb = 0, jLen, 0, jLen
			}

			for i0 := 0; i0 < M; i0 += mc {
				iE := min(i0+mc, M)
				i := i0
				for ; i+3 < iE; i += 4 {
					j := jLo
					for ; j+15 < jHi; j += 16 {
						microKernel4x16SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					for ; j+7 < jHi; j += 8 {
						microKernel4x8SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					for ; j+3 < jHi; j += 4 {
						microKernel4x4(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					if j < jHi {
						microKernelMxN(aM, bM, cM, i, j, kOff, kLen, K, ldb, N, 4, jHi-j)
					}
				}
				rem := iE - i
				if rem >= 2 {
					j := jLo
					for ; j+15 < jHi; j += 16 {
						microKernel2x16SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					for ; j+7 < jHi; j += 8 {
						microKernel2x8SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					if j < jHi {
						microKernelMxN(aM, bM, cM, i, j, kOff, kLen, K, ldb, N, 2, jHi-j)
					}
					i += 2
					rem -= 2
				}
				if rem >= 1 {
					j := jLo
					for ; j+15 < jHi; j += 16 {
						microKernel1x16SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					for ; j+7 < jHi; j += 8 {
						microKernel1x8SIMD(aM, bM, cM, i, j, kOff, kLen, K, ldb, N)
					}
					if j < jHi {
						microKernelMxN(aM, bM, cM, i, j, kOff, kLen, K, ldb, N, 1, jHi-j)
					}
				}
			}
		}
	}
}

// gemmF32ParallelColsSIMD 与 gemmF32ParallelCols 相同的列条带并行划分，
// 每个 worker 调用 SIMD tiled 版本。
func gemmF32ParallelColsSIMD(A, B, C []float32, M, N, K, maxWorkers int) {
	stripes := (N + nc - 1) / nc
	nWorkers := min(maxWorkers, stripes)
	if nWorkers <= 1 {
		gemmF32SIMD(A, B, C, M, N, K)
		return
	}
	chunk := (stripes + nWorkers - 1) / nWorkers * nc
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		jFrom := w * chunk
		if jFrom >= N {
			break
		}
		jTo := min(jFrom+chunk, N)
		wg.Add(1)
		go func(jFrom, jTo int) {
			defer wg.Done()
			gemmF32TiledColsSIMD(A, B, C, M, N, K, jFrom, jTo)
		}(jFrom, jTo)
	}
	wg.Wait()
}

// gemmF32WithBiasSIMD: GEMM 用 SIMD，bias 逐行累加仍保持标量（P0 不含 epilogue 融合）。
func gemmF32WithBiasSIMD(A, B, C []float32, M, N, K int, bias []float32) {
	gemmF32SIMD(A, B, C, M, N, K)
	// bias 加法按 8 列向量化：每个 C 行只做一次 load/add/store，尾部标量。
	// 加法顺序与标量逐元素 += 相同（每个元素独立），因此结果数值一致。
	for i := 0; i < M; i++ {
		bval := bias[i]
		bv := archsimd.BroadcastFloat32x8(bval)
		cRow := C[i*N : i*N+N : i*N+N] // BCE
		j := 0
		for ; j+7 < N; j += 8 {
			v := archsimd.LoadFloat32x8Slice(cRow[j : j+8 : j+8])
			v = v.Add(bv)
			v.StoreSlice(cRow[j : j+8 : j+8])
		}
		for ; j < N; j++ {
			cRow[j] += bval
		}
	}
}

// ---- 自动分派入口（只在 SIMD 构建中可用） ----

// gemmF32Auto: UseSIMD 关闭或 CPU 不支持时回退到现有标量 gemmF32（逐位一致）；
// 否则执行 SIMD tiled/simple GEMM。
func gemmF32Auto(A, B, C []float32, M, N, K int, kc *KernelConfig) {
	if kc.SIMDEnabled() {
		gemmF32SIMD(A, B, C, M, N, K)
		return
	}
	gemmF32(A, B, C, M, N, K)
}

func gemmF32ParallelColsAuto(A, B, C []float32, M, N, K, maxWorkers int, kc *KernelConfig) {
	if kc.SIMDEnabled() {
		gemmF32ParallelColsSIMD(A, B, C, M, N, K, maxWorkers)
		return
	}
	gemmF32ParallelCols(A, B, C, M, N, K, maxWorkers)
}

func gemmF32WithBiasAuto(A, B, C []float32, M, N, K int, bias []float32, kc *KernelConfig) {
	if kc.SIMDEnabled() {
		gemmF32WithBiasSIMD(A, B, C, M, N, K, bias)
		return
	}
	gemmF32WithBias(A, B, C, M, N, K, bias)
}
