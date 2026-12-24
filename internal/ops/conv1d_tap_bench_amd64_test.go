//go:build goexperiment.simd && amd64

package ops

import "testing"

// benchmarkConv1dTap5x16 为 K=11 的 5x16 内核提供同一输入的 Go/汇编对比基准。
// 基准只用于相对门禁，数值正确性由 TestConv1dTap5x16AsmMatchesGo 单独保证。
func benchmarkConv1dTap5x16(b *testing.B, useAsm bool) {
	const (
		Cdim, xpLen, N = 64, 256, 256
		K, dilation    = 11, 1
		i, j           = 0, 0
	)
	X := make([]float32, Cdim*xpLen+64)
	W := make([]float32, (i+5)*Cdim*K)
	C := make([]float32, (i+5)*N)
	bias := make([]float32, i+5)
	for p := range X {
		X[p] = float32((p*7+3)%17-8) * 0.01
	}
	for p := range W {
		W[p] = float32((p*5+1)%17-8) * 0.01
	}
	for p := range bias {
		bias[p] = float32(p) * 0.01
	}
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		if useAsm {
			conv1dTap5x16F32Asm(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		} else {
			conv1dTap5x16F32Go(X, W, C, bias, i, j, Cdim, K, dilation, xpLen, N)
		}
	}
}

func BenchmarkConv1dTap5x16AsmK11(b *testing.B) { benchmarkConv1dTap5x16(b, true) }
func BenchmarkConv1dTap5x16GoK11(b *testing.B)  { benchmarkConv1dTap5x16(b, false) }
