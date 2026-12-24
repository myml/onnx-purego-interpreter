//go:build goexperiment.simd && amd64

package ops

import (
	"sync"

	"simd/archsimd"
)

// 本文件是 internal/ops/gemm_packed.go 中 pre-packed 权重 GEMM 的 SIMD 版本。
// 仅使用 256-bit 的 Float32x8（AVX2+FMA；不使用 Float32x16/AVX-512）。
// PackMatMulB 已把 B 按 nr=8 排成每 k 行连续的 8 个 float32，因此 packed 微内核
// 每个 k 只需一次 LoadFloat32x8Slice + 每个输出行一次 Broadcast + FMA。
// 分块(mc=128)、k 面板(kc=128)、列尾(jLen<8)与行余数逻辑均与标量版一致。
//
// 该文件只在 GOEXPERIMENT=simd && amd64 构建中编译；默认构建使用
// gemm_packed_simd_fallback.go 的同名 Auto 包装。

// microKernelPacked4x8SIMD: C[4x8] += A[4xK] * packedB[Kx8]。
// packedB 为 PackMatMulB 的 (j 面板, k 面板) 布局，每个 k 行连续 nr=8 个 float32。
// 调用方保证 jLen >= 8（即 j0+8 <= N），否则应回退到标量 microKernelPacked4x8。
func microKernelPacked4x8SIMD(A, packedB, C []float32, i, j0, k0, kLen, lda, N int) {
	o0 := i*N + j0
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	o1 := o0 + N
	c1 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])
	o2 := o1 + N
	c2 := archsimd.LoadFloat32x8Slice(C[o2 : o2+8 : o2+8])
	o3 := o2 + N
	c3 := archsimd.LoadFloat32x8Slice(C[o3 : o3+8 : o3+8])

	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE
	a2 := A[(i+2)*lda+k0 : (i+2)*lda+k0+kLen : (i+2)*lda+k0+kLen] // BCE
	a3 := A[(i+3)*lda+k0 : (i+3)*lda+k0+kLen : (i+3)*lda+k0+kLen] // BCE

	bIdx := 0
	for k := 0; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(packedB[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k]).MulAdd(b, c1)
		c2 = archsimd.BroadcastFloat32x8(a2[k]).MulAdd(b, c2)
		c3 = archsimd.BroadcastFloat32x8(a3[k]).MulAdd(b, c3)
		bIdx += nr
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
	c2.StoreSlice(C[o2 : o2+8 : o2+8])
	c3.StoreSlice(C[o3 : o3+8 : o3+8])
}

// microKernelPacked2x8SIMD: C[2x8] += A[2xK] * packedB[Kx8]（行余数 2）。
func microKernelPacked2x8SIMD(A, packedB, C []float32, i, j0, k0, kLen, lda, N int) {
	o0 := i*N + j0
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	o1 := o0 + N
	c1 := archsimd.LoadFloat32x8Slice(C[o1 : o1+8 : o1+8])
	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen]             // BCE
	a1 := A[(i+1)*lda+k0 : (i+1)*lda+k0+kLen : (i+1)*lda+k0+kLen] // BCE
	bIdx := 0
	for k := 0; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(packedB[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		c1 = archsimd.BroadcastFloat32x8(a1[k]).MulAdd(b, c1)
		bIdx += nr
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
	c1.StoreSlice(C[o1 : o1+8 : o1+8])
}

// microKernelPacked1x8SIMD: C[1x8] += A[1xK] * packedB[Kx8]（M=1 或行余数 1）。
// 自回归 TTS/STT 的 M=1 decode 路径会直接受益。
func microKernelPacked1x8SIMD(A, packedB, C []float32, i, j0, k0, kLen, lda, N int) {
	o0 := i*N + j0
	c0 := archsimd.LoadFloat32x8Slice(C[o0 : o0+8 : o0+8])
	a0 := A[i*lda+k0 : i*lda+k0+kLen : i*lda+k0+kLen] // BCE
	bIdx := 0
	for k := 0; k < kLen; k++ {
		b := archsimd.LoadFloat32x8Slice(packedB[bIdx : bIdx+8 : bIdx+8])
		c0 = archsimd.BroadcastFloat32x8(a0[k]).MulAdd(b, c0)
		bIdx += nr
	}
	c0.StoreSlice(C[o0 : o0+8 : o0+8])
}

// gemmF32PackedSIMD 与 gemmF32Packed 的分块、面板偏移和余数处理一致：
// 满 8 列用 packed SIMD 微内核（4x8/2x8/1x8），jLen<8 的列尾回退标量。
func gemmF32PackedSIMD(A []float32, pb *PackedB, C []float32, M int) {
	K, N := pb.K, pb.N
	packed := pb.Data
	nPanels := (N + nr - 1) / nr

	for i0 := 0; i0 < M; i0 += mc {
		iEnd := min(i0+mc, M)

		panelOff := 0
		for jp := 0; jp < nPanels; jp++ {
			j0 := jp * nr
			jEnd := min(j0+nr, N)
			jLen := jEnd - j0

			for k0 := 0; k0 < K; k0 += kc {
				kEnd := min(k0+kc, K)
				kLen := kEnd - k0

				i := i0
				if jLen >= 8 {
					for ; i+3 < iEnd; i += 4 {
						microKernelPacked4x8SIMD(A, packed[panelOff:], C, i, j0, k0, kLen, K, N)
					}
					if i+1 < iEnd {
						microKernelPacked2x8SIMD(A, packed[panelOff:], C, i, j0, k0, kLen, K, N)
						i += 2
					}
					if i < iEnd {
						microKernelPacked1x8SIMD(A, packed[panelOff:], C, i, j0, k0, kLen, K, N)
					}
				} else {
					// 列尾（N%8 != 0）与标量版完全相同的路径
					for ; i+3 < iEnd; i += 4 {
						microKernelPacked4x8(A, packed[panelOff:], C, i, j0, k0, kLen, K, N, jLen)
					}
					for ; i < iEnd; i++ {
						aRow := A[i*K+k0 : i*K+k0+kLen : i*K+k0+kLen]   // BCE
						cSlice := C[i*N+j0 : i*N+j0+jLen : i*N+j0+jLen] // BCE
						bp := packed[panelOff:]
						bIdx := 0
						for k := 0; k < kLen; k++ {
							aik := aRow[k]
							if aik == 0 {
								bIdx += nr
								continue
							}
							bSlice := bp[bIdx : bIdx+jLen : bIdx+jLen] // BCE
							for j := 0; j < jLen; j++ {
								cSlice[j] += aik * bSlice[j]
							}
							bIdx += nr
						}
					}
				}

				panelOff += kc * nr
			}
		}
	}
}

// gemmF32PackedParallelSIMD 与 gemmF32PackedParallel 的行块并行划分一致；
// 串行阈值（maxWorkers<=1 / M<8 / work<500k）保持原样，因此 M<8 的 decode
// 仍走单线程 SIMD packed 路径。各 worker 写 C 的互不重叠行区间，无需加锁。
func gemmF32PackedParallelSIMD(A []float32, pb *PackedB, C []float32, M, maxWorkers int) {
	if maxWorkers <= 1 || M < 8 || M*pb.N*pb.K < 500_000 {
		gemmF32PackedSIMD(A, pb, C, M)
		return
	}
	nWorkers := min(maxWorkers, (M+3)/4)
	chunk := ((M+nWorkers-1)/nWorkers + 3) &^ 3
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		i0 := w * chunk
		if i0 >= M {
			break
		}
		i1 := min(i0+chunk, M)
		wg.Add(1)
		go func(i0, i1 int) {
			defer wg.Done()
			gemmF32PackedSIMD(A[i0*pb.K:], pb, C[i0*pb.N:], i1-i0)
		}(i0, i1)
	}
	wg.Wait()
}

// gemmF32PackedParallelAuto: UseSIMD 关闭或 CPU 不支持时回退到现有标量
// gemmF32PackedParallel（逐位一致）；否则执行 SIMD packed GEMM。
func gemmF32PackedParallelAuto(A []float32, pb *PackedB, C []float32, M, maxWorkers int, kc *KernelConfig) {
	if kc.SIMDEnabled() {
		gemmF32PackedParallelSIMD(A, pb, C, M, maxWorkers)
		return
	}
	gemmF32PackedParallel(A, pb, C, M, maxWorkers)
}
