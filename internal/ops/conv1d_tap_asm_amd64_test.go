//go:build goexperiment.simd && amd64

package ops

import (
	"math/rand"
	"testing"
)

// TestConv1dTap5x16AsmMatchesGo 直接对比汇编与 Go 5x16 内核的逐位结果，
// 覆盖 K=3/7/11、dilation=1/2、bias 有/无和不同 i/j。
func TestConv1dTap5x16AsmMatchesGo(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, K := range []int{3, 7, 11} {
		for _, dil := range []int{1, 2} {
			for _, withBias := range []bool{false, true} {
				for _, i := range []int{0, 3} {
					for _, j := range []int{0, 16, 32} {
						Cdim := 5
						xpLen := 80
						N := 64
						X := make([]float32, Cdim*xpLen+32)
						W := make([]float32, (i+5)*Cdim*K)
						for p := range X {
							X[p] = float32(rng.NormFloat64())
						}
						for p := range W {
							W[p] = float32(rng.NormFloat64())
						}
						var bias []float32
						if withBias {
							bias = make([]float32, i+5)
							for p := range bias {
								bias[p] = float32(rng.NormFloat64())
							}
						}
						Cgo := make([]float32, (i+5)*N)
						Casm := make([]float32, (i+5)*N)
						conv1dTap5x16F32Go(X, W, Cgo, bias, i, j, Cdim, K, dil, xpLen, N)
						conv1dTap5x16F32Asm(X, W, Casm, bias, i, j, Cdim, K, dil, xpLen, N)
						for p := range Cgo {
							if Cgo[p] != Casm[p] {
								t.Fatalf("K=%d dil=%d bias=%v i=%d j=%d mismatch at %d: go=%v asm=%v",
									K, dil, withBias, i, j, p, Cgo[p], Casm[p])
							}
						}
					}
				}
			}
		}
	}
}
