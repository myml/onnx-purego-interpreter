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
// addBiasF32SIMD 给 C[M,N] 的每行加 bias[i]（8 列向量化）。供
// gemmF32WithBiasSIMD 与 conv1d 的 prepacked-B GEMM 共用。
func addBiasF32SIMD(C, bias []float32, M, N int) {
	addBiasF32SIMDParallel(C, bias, M, N, 1)
}

func gemmF32WithBiasSIMD(A, B, C []float32, M, N, K int, bias []float32) {
	gemmF32SIMD(A, B, C, M, N, K)
	addBiasF32SIMD(C, bias, M, N)
}

// addBiasF32SIMDParallel 按行并行地给 C[M,N] 每行加 bias[i]；bias 加法逐元素
// 顺序与标量一致，结果逐位一致。
func addBiasF32SIMDParallel(C, bias []float32, M, N, workers int) {
	// 注意：forEachRangeParallel 在 n<1024 时退化为单 worker（为普通 elementwise
	// 避免过度拆分），bias 行数通常 <1024，这里改用按行动态分配。
	forEachIndexParallel(M, workers, func(i int) {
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
	})
}

// ---- conv1d stride=1/group=1 dense：tap 融合微内核 ----
// 权重 W 保持原始 [OC][C][K] 布局，X 是零 padding 后的 xp[C][xpLen]；
// 对每个输出块累加 sum_{ic,k} W[oc,ic,k] * X[ic, k*d + j]。
// 与“按 tap 拆成 K 次 GEMM”相比：C 块的 load/store 从 K 次降为 1 次，且
// 无需 wRepack；按 (ic,k) 顺序累加也与原 im2col GEMM 的 Kdim=ic*K+k 顺序一致。

func conv1dTap2x16F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				c2 = a0.MulAdd(b1, c2)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				c3 = a1.MulAdd(b1, c3)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			c2 = a0.MulAdd(b1, c2)
			a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			c3 = a1.MulAdd(b1, c3)
			xBase += dilation
		}
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c2 = c2.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c1 = c1.Add(bv1)
		c3 = c3.Add(bv1)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	c2.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])

}

func conv1dTap2x8F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
				c1 = a1.MulAdd(b0, c1)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
}

func conv1dTap3x16F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	if K == 3 {
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xb := ic*xpLen + j
			wb := ic * 3
			{
				bo := xb
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+0])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+0])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+0])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
			}
			{
				bo := xb + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+1])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+1])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+1])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
			}
			{
				bo := xb + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+2])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+2])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+2])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
			}
		}
	} else {
		for ic := 0; ic < Cdim; ic++ {
			xBase := ic*xpLen + j
			wBase := ic * K
			d := dilation
			k := 0
			for ; k+4 < K; k += 5 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + 3*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + 4*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				xBase += 5 * dilation
			}
			for ; k+2 < K; k += 3 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
				}
				xBase += 3 * dilation
			}
			for ; k < K; k++ {
				b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
				b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
				xBase += dilation
			}
		}
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c4 = c4.Add(bv2)
		c5 = c5.Add(bv2)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c4.StoreSlice(C[o2 : o2+8 : o2+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c5.StoreSlice(C[o2+8 : o2+16 : o2+16])

}

func conv1dTap3x8F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
				c2 = a2.MulAdd(b0, c2)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
				c2 = a2.MulAdd(b0, c2)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
				c2 = a2.MulAdd(b0, c2)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
			c2 = a2.MulAdd(b0, c2)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
}

func conv1dTap3x4F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		for k := 0; k < K; k++ {
			b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
			a0 := archsimd.BroadcastFloat32x4(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x4(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			a2 := archsimd.BroadcastFloat32x4(W[w2+wBase+k])
			c2 = a2.MulAdd(b0, c2)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
}

func conv1dK1Tap3x16F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+16 : xBase+16])
		b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		c1 = a0.MulAdd(b1, c1)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c2 = a1.MulAdd(b0, c2)
		c3 = a1.MulAdd(b1, c3)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c4 = a2.MulAdd(b0, c4)
		c5 = a2.MulAdd(b1, c5)
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c4 = c4.Add(bv2)
		c5 = c5.Add(bv2)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c4.StoreSlice(C[o2 : o2+8 : o2+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c5.StoreSlice(C[o2+8 : o2+16 : o2+16])

}

func conv1dK1Tap3x8F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
}

func conv1dK1Tap3x4F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
		a0 := archsimd.BroadcastFloat32x4(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x4(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x4(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
}

// conv1dTap5x16AsmEnabled 控制 K=3/7/11 是否走 AVX2+FMA Go 汇编内核（A/B 与回退用）。
var conv1dTap5x16AsmEnabled = true

//go:noescape
func conv1dTap5x16F32Asm(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int)

// conv1dTap5x16F32 是 5 行 x 16 列融合 tap 内核入口：K=3/7/11 走 Go 汇编，
// 其它 K 或关闭开关时走原 Go 实现。两条路径保持同一累加顺序与数值语义。
func conv1dTap5x16F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	if conv1dTap5x16AsmEnabled && (K == 3 || K == 7 || K == 11) {
		conv1dTap5x16F32Asm(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		return
	}
	conv1dTap5x16F32Go(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
}

func conv1dTap5x16F32Go(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c6 := archsimd.BroadcastFloat32x8(0)
	c8 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	c7 := archsimd.BroadcastFloat32x8(0)
	c9 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	w4 := w3 + Cdim*K
	if K == 3 {
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xb := ic*xpLen + j
			wb := ic * 3
			{
				bo := xb
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+0])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+0])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+0])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+0])
				c6 = a3.MulAdd(b0, c6)
				c7 = a3.MulAdd(b1, c7)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+0])
				c8 = a4.MulAdd(b0, c8)
				c9 = a4.MulAdd(b1, c9)
			}
			{
				bo := xb + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+1])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+1])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+1])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+1])
				c6 = a3.MulAdd(b0, c6)
				c7 = a3.MulAdd(b1, c7)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+1])
				c8 = a4.MulAdd(b0, c8)
				c9 = a4.MulAdd(b1, c9)
			}
			{
				bo := xb + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+2])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+2])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+2])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+2])
				c6 = a3.MulAdd(b0, c6)
				c7 = a3.MulAdd(b1, c7)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+2])
				c8 = a4.MulAdd(b0, c8)
				c9 = a4.MulAdd(b1, c9)
			}
		}
	} else {
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xBase := ic*xpLen + j
			wBase := ic * K
			k := 0
			for ; k+4 < K; k += 5 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+0])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+1])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+2])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + 3*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+3])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+3])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + 4*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+4])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+4])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				xBase += 5 * dilation
			}
			for ; k+2 < K; k += 3 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+0])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+1])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c1 = a0.MulAdd(b1, c1)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c2 = a1.MulAdd(b0, c2)
					c3 = a1.MulAdd(b1, c3)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c4 = a2.MulAdd(b0, c4)
					c5 = a2.MulAdd(b1, c5)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c6 = a3.MulAdd(b0, c6)
					c7 = a3.MulAdd(b1, c7)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+2])
					c8 = a4.MulAdd(b0, c8)
					c9 = a4.MulAdd(b1, c9)
				}
				xBase += 3 * dilation
			}
			for ; k < K; k++ {
				b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
				b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
				c2 = a1.MulAdd(b0, c2)
				c3 = a1.MulAdd(b1, c3)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
				c4 = a2.MulAdd(b0, c4)
				c5 = a2.MulAdd(b1, c5)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k])
				c6 = a3.MulAdd(b0, c6)
				c7 = a3.MulAdd(b1, c7)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k])
				c8 = a4.MulAdd(b0, c8)
				c9 = a4.MulAdd(b1, c9)
				xBase += dilation
			}
		}
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c4 = c4.Add(bv2)
		c5 = c5.Add(bv2)
		bv3 := archsimd.BroadcastFloat32x8(bias[i+3])
		c6 = c6.Add(bv3)
		c7 = c7.Add(bv3)
		bv4 := archsimd.BroadcastFloat32x8(bias[i+4])
		c8 = c8.Add(bv4)
		c9 = c9.Add(bv4)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c4.StoreSlice(C[o2 : o2+8 : o2+8])
	c6.StoreSlice(C[o3 : o3+8 : o3+8])
	c8.StoreSlice(C[o4 : o4+8 : o4+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c5.StoreSlice(C[o2+8 : o2+16 : o2+16])
	c7.StoreSlice(C[o3+8 : o3+16 : o3+16])
	c9.StoreSlice(C[o4+8 : o4+16 : o4+16])

}

func conv1dTap5x8F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	w4 := w3 + Cdim*K
	if K == 3 {
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xb := ic*xpLen + j
			wb := ic * 3
			{
				bo := xb
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+0])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+0])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+0])
				c3 = a3.MulAdd(b0, c3)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+0])
				c4 = a4.MulAdd(b0, c4)
			}
			{
				bo := xb + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+1])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+1])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+1])
				c3 = a3.MulAdd(b0, c3)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+1])
				c4 = a4.MulAdd(b0, c4)
			}
			{
				bo := xb + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+2])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+2])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+2])
				c3 = a3.MulAdd(b0, c3)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wb+2])
				c4 = a4.MulAdd(b0, c4)
			}
		}
	} else {
		for ic := 0; ic < Cdim; ic++ {
			xBase := ic*xpLen + j
			wBase := ic * K
			d := dilation
			k := 0
			for ; k+4 < K; k += 5 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+0])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+1])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+2])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + 3*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+3])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+3])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + 4*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+4])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+4])
					c4 = a4.MulAdd(b0, c4)
				}
				xBase += 5 * dilation
			}
			for ; k+2 < K; k += 3 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+0])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+1])
					c4 = a4.MulAdd(b0, c4)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c1 = a1.MulAdd(b0, c1)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c2 = a2.MulAdd(b0, c2)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c3 = a3.MulAdd(b0, c3)
					a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k+2])
					c4 = a4.MulAdd(b0, c4)
				}
				xBase += 3 * dilation
			}
			for ; k < K; k++ {
				b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k])
				c3 = a3.MulAdd(b0, c3)
				a4 := archsimd.BroadcastFloat32x8(W[w4+wBase+k])
				c4 = a4.MulAdd(b0, c4)
				xBase += dilation
			}
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x8(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
	if bias != nil {
		c4 = c4.Add(archsimd.BroadcastFloat32x8(bias[i+4]))
	}
	c4.StoreSlice(C[o4 : o4+8 : o4+8])
}

func conv1dTap5x4F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	c3 := archsimd.BroadcastFloat32x4(0)
	c4 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	w4 := w3 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		for k := 0; k < K; k++ {
			b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
			a0 := archsimd.BroadcastFloat32x4(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x4(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			a2 := archsimd.BroadcastFloat32x4(W[w2+wBase+k])
			c2 = a2.MulAdd(b0, c2)
			a3 := archsimd.BroadcastFloat32x4(W[w3+wBase+k])
			c3 = a3.MulAdd(b0, c3)
			a4 := archsimd.BroadcastFloat32x4(W[w4+wBase+k])
			c4 = a4.MulAdd(b0, c4)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x4(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+4 : o3+4])
	if bias != nil {
		c4 = c4.Add(archsimd.BroadcastFloat32x4(bias[i+4]))
	}
	c4.StoreSlice(C[o4 : o4+4 : o4+4])
}

func conv1dK1Tap5x16F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c6 := archsimd.BroadcastFloat32x8(0)
	c8 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	c7 := archsimd.BroadcastFloat32x8(0)
	c9 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	w4 := w3 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+16 : xBase+16])
		b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		c1 = a0.MulAdd(b1, c1)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c2 = a1.MulAdd(b0, c2)
		c3 = a1.MulAdd(b1, c3)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c4 = a2.MulAdd(b0, c4)
		c5 = a2.MulAdd(b1, c5)
		a3 := archsimd.BroadcastFloat32x8(W[w3+ic])
		c6 = a3.MulAdd(b0, c6)
		c7 = a3.MulAdd(b1, c7)
		a4 := archsimd.BroadcastFloat32x8(W[w4+ic])
		c8 = a4.MulAdd(b0, c8)
		c9 = a4.MulAdd(b1, c9)
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c4 = c4.Add(bv2)
		c5 = c5.Add(bv2)
		bv3 := archsimd.BroadcastFloat32x8(bias[i+3])
		c6 = c6.Add(bv3)
		c7 = c7.Add(bv3)
		bv4 := archsimd.BroadcastFloat32x8(bias[i+4])
		c8 = c8.Add(bv4)
		c9 = c9.Add(bv4)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c4.StoreSlice(C[o2 : o2+8 : o2+8])
	c6.StoreSlice(C[o3 : o3+8 : o3+8])
	c8.StoreSlice(C[o4 : o4+8 : o4+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c5.StoreSlice(C[o2+8 : o2+16 : o2+16])
	c7.StoreSlice(C[o3+8 : o3+16 : o3+16])
	c9.StoreSlice(C[o4+8 : o4+16 : o4+16])

}

func conv1dK1Tap5x8F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	w4 := w3 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
		a3 := archsimd.BroadcastFloat32x8(W[w3+ic])
		c3 = a3.MulAdd(b0, c3)
		a4 := archsimd.BroadcastFloat32x8(W[w4+ic])
		c4 = a4.MulAdd(b0, c4)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x8(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
	if bias != nil {
		c4 = c4.Add(archsimd.BroadcastFloat32x8(bias[i+4]))
	}
	c4.StoreSlice(C[o4 : o4+8 : o4+8])
}

func conv1dK1Tap5x4F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	o4 := o3 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	c3 := archsimd.BroadcastFloat32x4(0)
	c4 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	w4 := w3 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
		a0 := archsimd.BroadcastFloat32x4(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x4(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x4(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
		a3 := archsimd.BroadcastFloat32x4(W[w3+ic])
		c3 = a3.MulAdd(b0, c3)
		a4 := archsimd.BroadcastFloat32x4(W[w4+ic])
		c4 = a4.MulAdd(b0, c4)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x4(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+4 : o3+4])
	if bias != nil {
		c4 = c4.Add(archsimd.BroadcastFloat32x4(bias[i+4]))
	}
	c4.StoreSlice(C[o4 : o4+4 : o4+4])
}

func conv1dK1Tap4x16F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c6 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	c7 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+16 : xBase+16])
		b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		c1 = a0.MulAdd(b1, c1)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c2 = a1.MulAdd(b0, c2)
		c3 = a1.MulAdd(b1, c3)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c4 = a2.MulAdd(b0, c4)
		c5 = a2.MulAdd(b1, c5)
		a3 := archsimd.BroadcastFloat32x8(W[w3+ic])
		c6 = a3.MulAdd(b0, c6)
		c7 = a3.MulAdd(b1, c7)
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c4 = c4.Add(bv2)
		c5 = c5.Add(bv2)
		bv3 := archsimd.BroadcastFloat32x8(bias[i+3])
		c6 = c6.Add(bv3)
		c7 = c7.Add(bv3)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c4.StoreSlice(C[o2 : o2+8 : o2+8])
	c6.StoreSlice(C[o3 : o3+8 : o3+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c5.StoreSlice(C[o2+8 : o2+16 : o2+16])
	c7.StoreSlice(C[o3+8 : o3+16 : o3+16])

}

func conv1dK1Tap4x8F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x8(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
		a3 := archsimd.BroadcastFloat32x8(W[w3+ic])
		c3 = a3.MulAdd(b0, c3)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x8(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
}

func conv1dK1Tap4x4F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	c3 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	w2 := w1 + Cdim
	w3 := w2 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
		a0 := archsimd.BroadcastFloat32x4(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x4(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
		a2 := archsimd.BroadcastFloat32x4(W[w2+ic])
		c2 = a2.MulAdd(b0, c2)
		a3 := archsimd.BroadcastFloat32x4(W[w3+ic])
		c3 = a3.MulAdd(b0, c3)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x4(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+4 : o3+4])
}

func conv1dK1Tap2x16F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+16 : xBase+16])
		b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		c1 = a0.MulAdd(b1, c1)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c2 = a1.MulAdd(b0, c2)
		c3 = a1.MulAdd(b1, c3)
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c2 = c2.Add(bv1)
		c3 = c3.Add(bv1)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c2.StoreSlice(C[o1 : o1+8 : o1+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c3.StoreSlice(C[o1+8 : o1+16 : o1+16])

}

func conv1dK1Tap2x8F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x8(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
}

func conv1dK1Tap2x4F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim
	w1 := w0 + Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
		a0 := archsimd.BroadcastFloat32x4(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		a1 := archsimd.BroadcastFloat32x4(W[w1+ic])
		c1 = a1.MulAdd(b0, c1)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
}

func conv1dK1Tap1x16F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+16 : xBase+16])
		b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
		c1 = a0.MulAdd(b1, c1)
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])

}

func conv1dK1Tap1x8F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
		a0 := archsimd.BroadcastFloat32x8(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
}

func conv1dK1Tap1x4F32(X, W, C, bias []float32, i, j, Cdim, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
		a0 := archsimd.BroadcastFloat32x4(W[w0+ic])
		c0 = a0.MulAdd(b0, c0)
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
}

func conv1dTap4x4F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	c2 := archsimd.BroadcastFloat32x4(0)
	c3 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		for k := 0; k < K; k++ {
			b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
			a0 := archsimd.BroadcastFloat32x4(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x4(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			a2 := archsimd.BroadcastFloat32x4(W[w2+wBase+k])
			c2 = a2.MulAdd(b0, c2)
			a3 := archsimd.BroadcastFloat32x4(W[w3+wBase+k])
			c3 = a3.MulAdd(b0, c3)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x4(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+4 : o2+4])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x4(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+4 : o3+4])
}

func conv1dTap2x4F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	c0 := archsimd.BroadcastFloat32x4(0)
	c1 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		for k := 0; k < K; k++ {
			b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
			a0 := archsimd.BroadcastFloat32x4(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x4(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x4(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+4 : o1+4])
}

func conv1dTap1x4F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x4(0)
	w0 := i * Cdim * K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		for k := 0; k < K; k++ {
			b0 := archsimd.LoadFloat32x4Slice(X[xBase : xBase+4 : xBase+4])
			a0 := archsimd.BroadcastFloat32x4(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x4(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+4 : o0+4])
}

func conv1dTap4x16F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	c4 := archsimd.BroadcastFloat32x8(0)
	c5 := archsimd.BroadcastFloat32x8(0)
	c6 := archsimd.BroadcastFloat32x8(0)
	c7 := archsimd.BroadcastFloat32x8(0)

	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	if K == 3 {
		// TTS 绝大多数 dense Conv1d 为 K=3：显式展开 3 个 tap，避免内层循环开销，
		// 并让 3 个 tap 的 B/A 访问连续；结果累加顺序仍为 (ic, k=0,1,2)。
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xb := ic*xpLen + j
			wb := ic * 3
			{
				bo := xb
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+0])
				c0 = a0.MulAdd(b0, c0)
				c4 = a0.MulAdd(b1, c4)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+0])
				c1 = a1.MulAdd(b0, c1)
				c5 = a1.MulAdd(b1, c5)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+0])
				c2 = a2.MulAdd(b0, c2)
				c6 = a2.MulAdd(b1, c6)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+0])
				c3 = a3.MulAdd(b0, c3)
				c7 = a3.MulAdd(b1, c7)
			}
			{
				bo := xb + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+1])
				c0 = a0.MulAdd(b0, c0)
				c4 = a0.MulAdd(b1, c4)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+1])
				c1 = a1.MulAdd(b0, c1)
				c5 = a1.MulAdd(b1, c5)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+1])
				c2 = a2.MulAdd(b0, c2)
				c6 = a2.MulAdd(b1, c6)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+1])
				c3 = a3.MulAdd(b0, c3)
				c7 = a3.MulAdd(b1, c7)
			}
			{
				bo := xb + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wb+2])
				c0 = a0.MulAdd(b0, c0)
				c4 = a0.MulAdd(b1, c4)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wb+2])
				c1 = a1.MulAdd(b0, c1)
				c5 = a1.MulAdd(b1, c5)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wb+2])
				c2 = a2.MulAdd(b0, c2)
				c6 = a2.MulAdd(b1, c6)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wb+2])
				c3 = a3.MulAdd(b0, c3)
				c7 = a3.MulAdd(b1, c7)
			}
		}
	} else {
		d := dilation
		for ic := 0; ic < Cdim; ic++ {
			xBase := ic*xpLen + j
			wBase := ic * K
			k := 0
			for ; k+4 < K; k += 5 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + 3*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+3])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + 4*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+4])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				xBase += 5 * dilation
			}
			for ; k+2 < K; k += 3 {
				{
					bo := xBase
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				{
					bo := xBase + 2*d
					b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
					b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
					a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
					c0 = a0.MulAdd(b0, c0)
					c4 = a0.MulAdd(b1, c4)
					a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
					c1 = a1.MulAdd(b0, c1)
					c5 = a1.MulAdd(b1, c5)
					a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
					c2 = a2.MulAdd(b0, c2)
					c6 = a2.MulAdd(b1, c6)
					a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
					c3 = a3.MulAdd(b0, c3)
					c7 = a3.MulAdd(b1, c7)
				}
				xBase += 3 * dilation
			}
			for ; k < K; k++ {
				b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
				b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
				c0 = a0.MulAdd(b0, c0)
				c4 = a0.MulAdd(b1, c4)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
				c1 = a1.MulAdd(b0, c1)
				c5 = a1.MulAdd(b1, c5)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
				c2 = a2.MulAdd(b0, c2)
				c6 = a2.MulAdd(b1, c6)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k])
				c3 = a3.MulAdd(b0, c3)
				c7 = a3.MulAdd(b1, c7)
				xBase += dilation
			}
		}
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c4 = c4.Add(bv0)
		bv1 := archsimd.BroadcastFloat32x8(bias[i+1])
		c1 = c1.Add(bv1)
		c5 = c5.Add(bv1)
		bv2 := archsimd.BroadcastFloat32x8(bias[i+2])
		c2 = c2.Add(bv2)
		c6 = c6.Add(bv2)
		bv3 := archsimd.BroadcastFloat32x8(bias[i+3])
		c3 = c3.Add(bv3)
		c7 = c7.Add(bv3)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
	c4.StoreSlice(C[o0+8 : o0+16 : o0+16])
	c5.StoreSlice(C[o1+8 : o1+16 : o1+16])
	c6.StoreSlice(C[o2+8 : o2+16 : o2+16])
	c7.StoreSlice(C[o3+8 : o3+16 : o3+16])

}

func conv1dTap4x8F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	o1 := o0 + N
	o2 := o1 + N
	o3 := o2 + N
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	c2 := archsimd.BroadcastFloat32x8(0)
	c3 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	w1 := w0 + Cdim*K
	w2 := w1 + Cdim*K
	w3 := w2 + Cdim*K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+3])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+3])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+3])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+4])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+4])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+4])
				c3 = a3.MulAdd(b0, c3)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+0])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+0])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+0])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+1])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+1])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+1])
				c3 = a3.MulAdd(b0, c3)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k+2])
				c1 = a1.MulAdd(b0, c1)
				a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k+2])
				c2 = a2.MulAdd(b0, c2)
				a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k+2])
				c3 = a3.MulAdd(b0, c3)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			a1 := archsimd.BroadcastFloat32x8(W[w1+wBase+k])
			c1 = a1.MulAdd(b0, c1)
			a2 := archsimd.BroadcastFloat32x8(W[w2+wBase+k])
			c2 = a2.MulAdd(b0, c2)
			a3 := archsimd.BroadcastFloat32x8(W[w3+wBase+k])
			c3 = a3.MulAdd(b0, c3)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	if bias != nil {
		c1 = c1.Add(archsimd.BroadcastFloat32x8(bias[i+1]))
	}
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	if bias != nil {
		c2 = c2.Add(archsimd.BroadcastFloat32x8(bias[i+2]))
	}
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	if bias != nil {
		c3 = c3.Add(archsimd.BroadcastFloat32x8(bias[i+3]))
	}
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
}

func conv1dTap1x16F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x8(0)
	c1 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				b1 := archsimd.LoadFloat32x8Slice(X[bo+8 : bo+16 : bo+16])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
				c1 = a0.MulAdd(b1, c1)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			b1 := archsimd.LoadFloat32x8Slice(X[xBase+8 : xBase+16 : xBase+16])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			c1 = a0.MulAdd(b1, c1)
			xBase += dilation
		}
	}
	if bias != nil {
		bv0 := archsimd.BroadcastFloat32x8(bias[i+0])
		c0 = c0.Add(bv0)
		c1 = c1.Add(bv0)
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o0+8 : o0+16 : o0+16])

}

func conv1dTap1x8F32(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	o0 := i*N + j
	c0 := archsimd.BroadcastFloat32x8(0)
	w0 := i * Cdim * K
	for ic := 0; ic < Cdim; ic++ {
		xBase := ic*xpLen + j
		wBase := ic * K
		d := dilation
		k := 0
		for ; k+4 < K; k += 5 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + 3*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+3])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + 4*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+4])
				c0 = a0.MulAdd(b0, c0)
			}
			xBase += 5 * dilation
		}
		for ; k+2 < K; k += 3 {
			{
				bo := xBase
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+0])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+1])
				c0 = a0.MulAdd(b0, c0)
			}
			{
				bo := xBase + 2*d
				b0 := archsimd.LoadFloat32x8Slice(X[bo : bo+8 : bo+8])
				a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k+2])
				c0 = a0.MulAdd(b0, c0)
			}
			xBase += 3 * dilation
		}
		for ; k < K; k++ {
			b0 := archsimd.LoadFloat32x8Slice(X[xBase : xBase+8 : xBase+8])
			a0 := archsimd.BroadcastFloat32x8(W[w0+wBase+k])
			c0 = a0.MulAdd(b0, c0)
			xBase += dilation
		}
	}
	if bias != nil {
		c0 = c0.Add(archsimd.BroadcastFloat32x8(bias[i+0]))
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
}

// conv1dTapRowsF32 计算 C 的前 rows 行（1..4）在列 [jLo,jHi) 上的结果：
// 按 rows 拆成 4/2/1 行内核组合；权重 W 与输出 C 的 row 0 都对应本组起始行
// （调用方负责切片 W/C）。jLo/jHi 为 4 的倍数（列由 16/8 块 + 可选 4 列 128-bit
// 尾内核覆盖，无标量尾）。
// X 为 xp 的起点，xpLen 是 X 的行 stride，N 是 C 的行 stride。
func conv1dTapRowsF32(X, W, C, bias []float32, rows, Cdim, K, dilation, xpLen, N, jLo, jHi int) {
	i := 0
	if rows >= 5 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dTap5x16F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dTap5x8F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		if j+3 < jHi {
			conv1dTap5x4F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		i += 5
		rows -= 5
	}
	if rows >= 4 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dTap4x16F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dTap4x8F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		if j+3 < jHi {
			conv1dTap4x4F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		i += 4
		rows -= 4
	}
	if rows >= 3 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dTap3x16F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dTap3x8F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		if j+3 < jHi {
			conv1dTap3x4F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		i += 3
		rows -= 3
	}
	if rows >= 2 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dTap2x16F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dTap2x8F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		if j+3 < jHi {
			conv1dTap2x4F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		i += 2
		rows -= 2
	}
	if rows >= 1 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dTap1x16F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dTap1x8F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
		if j+3 < jHi {
			conv1dTap1x4F32(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
	}
}

// conv1dK1RowsF32 计算 K=1 的 C 前 rows 行（1..5）在列 [jLo,jHi) 上的结果；
// 权重按 [OC][C] 行主序读取，无内层 k 循环；按 5/4/2/1 行组合覆盖所有行。
func conv1dK1RowsF32(X, W, C, bias []float32, rows, Cdim, xpLen, N, jLo, jHi int) {
	i := 0
	if rows >= 5 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dK1Tap5x16F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dK1Tap5x8F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		if j+3 < jHi {
			conv1dK1Tap5x4F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		i += 5
		rows -= 5
	}
	if rows >= 4 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dK1Tap4x16F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dK1Tap4x8F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		if j+3 < jHi {
			conv1dK1Tap4x4F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		i += 4
		rows -= 4
	}
	if rows >= 3 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dK1Tap3x16F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dK1Tap3x8F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		if j+3 < jHi {
			conv1dK1Tap3x4F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		i += 3
		rows -= 3
	}
	if rows >= 2 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dK1Tap2x16F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dK1Tap2x8F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		if j+3 < jHi {
			conv1dK1Tap2x4F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		i += 2
		rows -= 2
	}
	if rows >= 1 {
		j := jLo
		for ; j+15 < jHi; j += 16 {
			conv1dK1Tap1x16F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		for ; j+7 < jHi; j += 8 {
			conv1dK1Tap1x8F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
		if j+3 < jHi {
			conv1dK1Tap1x4F32(X, W, C, bias, i, j, Cdim, xpLen, N)
		}
	}
}

// conv1dTapGroupSize 返回行分组大小：默认 5 行（5x16 的 B load/FMA 比 4x16 低
// 20%）；若 5 行分组不足以填满 worker 数（如 OC=8、workers=4）则回退 4 行，
// 以保持并行度；单线程时优先 5 行。
func conv1dTapGroupSize(OC, maxWorkers int) int {
	if OC > 0 && conv1dTap5RowsEnabled {
		n5 := (OC + 4) / 5
		if maxWorkers <= 1 || n5 >= maxWorkers {
			return 5
		}
	}
	return 4
}

// conv1dF32FusedTapGemm 是 stride=1、group=1 dense conv1d 的 tap 融合实现：
// 一次构造 xp，按输出通道行并行；每个 4x16/4x8/1x16 输出块的所有 (ic,k)
// 累加都在寄存器中完成，C 只 load/store 一次；权重保持原始 [OC][C][K] 布局。
// 支持 dilation、正/负 pad（裁剪）、K=1、N>1、任意 M/N 尾块。
func conv1dF32FusedTapGemm(
	xData, wData, biasData, outData []float32,
	N, C, L, OC, K, dilation, padLeft, outL, maxWorkers int,
) bool {
	if !simdCPUAvailable() {
		return false
	}
	if C <= 0 || OC <= 0 || K <= 0 || L < 0 || outL <= 0 || dilation <= 0 {
		return false
	}
	if activeConvConfig == nil || !activeConvConfig.SIMDEnabled() || !activeConvConfig.TiledGEMMEnabled() {
		return false
	}
	xpLen := outL + (K-1)*dilation
	if xpLen <= 0 {
		return false
	}
	// 输出列数向上取整到 4（窄尾）或 8（宽尾）的倍数；16/8 块之后若有 4 列
	// 余数，用 128-bit 的 4x4/2x4/1x4 尾内核（N150 的 256-bit AVX2 为双 128-bit
	// uop，尾块用 128-bit 可少用 uop）。paddedN!=outL 时先写入 worker 私有
	// scratch（4×paddedN），再仅复制前 outL 列；无标量列尾，避免了 im2col、
	// 权重重排以及 C 输出块的 K 次 load/store。
	paddedN := (outL + 7) &^ 7
	if conv1dTapNarrowTailsEnabled {
		paddedN = (outL + 3) &^ 3
	}
	xpStride := paddedN + (K-1)*dilation // 每行 xp 的行距；[xpLen,xpStride) 为 0
	xp := getFloat32Scratch(C * xpStride)
	defer putFloat32Scratch(xp)

	sLo := 0
	if padLeft < 0 {
		sLo = -padLeft
	}
	if sLo > L {
		sLo = L
	}
	sHi := xpLen - padLeft // = L + padRight
	if sHi > L {
		sHi = L
	}
	if sHi < 0 {
		sHi = 0
	}
	if sLo > sHi {
		sLo = sHi
	}
	qStart := sLo + padLeft
	nCopy := sHi - sLo

	for n := 0; n < N; n++ {
		clear(xp)
		if nCopy > 0 {
			for ic := 0; ic < C; ic++ {
				src := xData[(n*C+ic)*L+sLo : (n*C+ic)*L+sHi]
				dst := xp[ic*xpStride+qStart : ic*xpStride+qStart+nCopy]
				copy(dst, src)
			}
		}
		oSlice := outData[n*OC*outL : (n+1)*OC*outL]
		// 以 4 行为一组动态分配给 worker（不能用 forEachRangeParallel(OC)：
		// 它在 OC<1024 时只开 1 个 worker，TTS 的 OC 通常 ≤768）。
		groupSize := conv1dTapGroupSize(OC, maxWorkers)
		nGroups := (OC + groupSize - 1) / groupSize
		// 细粒度并行：5 行组在 OC=16/32/64/128 等情况下与 4 worker 不整除，
		// 尾组/波次不均会浪费核。直接输出路径下再按输出列切 2–4 块，保留 5x16
		// 内核的效率，同时增加动态任务数量以改善负载均衡。
		colChunks := 1
		if maxWorkers > 1 && paddedN == outL && outL >= 32 {
			switch {
			case nGroups < 2*maxWorkers:
				colChunks = 4
			case nGroups%maxWorkers != 0:
				colChunks = 2
			}
		}
		if colChunks > 1 {
			colChunk := ((outL+colChunks-1)/colChunks + 3) &^ 3
			if colChunk < 4 {
				colChunk = 4
			}
			nCol := (outL + colChunk - 1) / colChunk
			nTasks := nGroups * nCol
			forEachIndexParallel(nTasks, maxWorkers, func(t int) {
				gi := t / nCol
				ci := t % nCol
				i0 := gi * groupSize
				rows := min(groupSize, OC-i0)
				jLo := ci * colChunk
				jHi := min(jLo+colChunk, outL)
				if jLo >= jHi {
					return
				}
				wGroup := wData[i0*C*K:]
				var biasGroup []float32
				if biasData != nil {
					biasGroup = biasData[i0:]
				}
				conv1dTapRowsF32(xp, wGroup, oSlice[i0*outL:], biasGroup, rows, C, K, dilation, xpStride, outL, jLo, jHi)
			})
			continue
		}
		forEachIndexParallel(nGroups, maxWorkers, func(gi int) {
			i0 := gi * groupSize
			rows := min(groupSize, OC-i0)
			wGroup := wData[i0*C*K:]
			var biasGroup []float32
			if biasData != nil {
				biasGroup = biasData[i0:]
			}
			if paddedN == outL {
				// 直接写真实输出（outL 是 8 的倍数，C 块初始为 0）。
				conv1dTapRowsF32(xp, wGroup, oSlice[i0*outL:], biasGroup, rows, C, K, dilation, xpStride, outL, 0, outL)
				return
			}
			// 列数非 8 倍数：先算到 scratch，再复制前 outL 列。
			buf := make([]float32, groupSize*paddedN)
			conv1dTapRowsF32(xp, wGroup, buf, biasGroup, rows, C, K, dilation, xpStride, paddedN, 0, paddedN)
			for r := 0; r < rows; r++ {
				copy(oSlice[(i0+r)*outL:(i0+r)*outL+outL], buf[r*paddedN:r*paddedN+outL])
			}
		})
	}
	return true
}

// conv1dF32K1TapGemm 是 1x1、stride=1、无 pad、group=1 conv1d 的 tap 融合
// 快速路径（K=1）：输入切片 [C,L] 直接作为 X，无 im2col、无 B panel、无权重
// 重排；L%8!=0 时只在 scratch 中把每行补零到 8 列，输出写入每 worker 的
// scratch 后仅复制前 L 列。只在 SIMD + tiled 构建中由 conv1dF32Fast 调用。
func conv1dF32K1TapGemm(
	xData, wData, biasData, outData []float32,
	N, C, L, OC, maxWorkers int,
) bool {
	if !simdCPUAvailable() {
		return false
	}
	if C <= 0 || OC <= 0 || L <= 0 {
		return false
	}
	if activeConvConfig == nil || !activeConvConfig.SIMDEnabled() || !activeConvConfig.TiledGEMMEnabled() {
		return false
	}
	groupSize := conv1dTapGroupSize(OC, maxWorkers)
	nGroups := (OC + groupSize - 1) / groupSize
	paddedN := (L + 7) &^ 7
	if conv1dTapNarrowTailsEnabled {
		paddedN = (L + 3) &^ 3
	}
	if paddedN == L {
		for n := 0; n < N; n++ {
			xSlice := xData[n*C*L : (n+1)*C*L]
			oSlice := outData[n*OC*L : (n+1)*OC*L]
			forEachIndexParallel(nGroups, maxWorkers, func(gi int) {
				i0 := gi * groupSize
				rows := min(groupSize, OC-i0)
				var biasGroup []float32
				if biasData != nil {
					biasGroup = biasData[i0:]
				}
				if conv1dK1FastKernelEnabled {
					conv1dK1RowsF32(xSlice, wData[i0*C:], oSlice[i0*L:], biasGroup, rows, C, L, L, 0, L)
				} else {
					conv1dTapRowsF32(xSlice, wData[i0*C:], oSlice[i0*L:], biasGroup, rows, C, 1, 1, L, L, 0, L)
				}
			})
		}
	} else {
		xp := getFloat32Scratch(C * paddedN)
		defer putFloat32Scratch(xp)
		for n := 0; n < N; n++ {
			clear(xp)
			for ic := 0; ic < C; ic++ {
				copy(xp[ic*paddedN:ic*paddedN+L], xData[(n*C+ic)*L:(n*C+ic+1)*L])
			}
			oSlice := outData[n*OC*L : (n+1)*OC*L]
			forEachIndexParallel(nGroups, maxWorkers, func(gi int) {
				i0 := gi * groupSize
				rows := min(groupSize, OC-i0)
				var biasGroup []float32
				if biasData != nil {
					biasGroup = biasData[i0:]
				}
				buf := make([]float32, groupSize*paddedN)
				if conv1dK1FastKernelEnabled {
					conv1dK1RowsF32(xp, wData[i0*C:], buf, biasGroup, rows, C, paddedN, paddedN, 0, paddedN)
				} else {
					conv1dTapRowsF32(xp, wData[i0*C:], buf, biasGroup, rows, C, 1, 1, paddedN, paddedN, 0, paddedN)
				}
				for r := 0; r < rows; r++ {
					copy(oSlice[(i0+r)*L:(i0+r)*L+L], buf[r*paddedN:r*paddedN+L])
				}
			})
		}
	}
	return true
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
