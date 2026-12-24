//go:build arm64

package ops

import (
	"math"
	"math/rand"
	"testing"
)

// tap5x16ARef 是 arm64 数值测试用的简单标量参考实现，只用于验证 NEON 汇编的
// 索引/累加/写回逻辑，不代表运行时路径（运行时 arm64 仍走纯 Go 回退）。
func tap5x16ARef(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int) {
	for r := 0; r < 5; r++ {
		for col := 0; col < 16; col++ {
			oC := (i+r)*N + j + col
			sum := float32(0)
			for ic := 0; ic < Cdim; ic++ {
				xb := ic*xpLen + j + col
				for k := 0; k < K; k++ {
					w := W[(i+r)*Cdim*K+ic*K+k]
					x := X[xb+k*dilation]
					sum += w * x
				}
			}
			if bias != nil {
				sum += bias[i+r]
			}
			C[oC] = sum
		}
	}
}

func TestConv1dTap5x16AsmMatchesRefARM64(t *testing.T) {
	// 小整数输入：FMA 与标量乘加在结果范围内均精确，可直接逐位比较。
	for _, K := range []int{3, 7, 11} {
		for _, dil := range []int{1, 2} {
			for _, withBias := range []bool{false, true} {
				for _, i := range []int{0, 3} {
					for _, j := range []int{0, 16, 32} {
						Cdim, xpLen, N := 5, 80, 64
						X := make([]float32, Cdim*xpLen+32)
						W := make([]float32, (i+5)*Cdim*K)
						for p := range X {
							X[p] = float32((p*7+3)%9 - 4)
						}
						for p := range W {
							W[p] = float32((p*5+1)%7 - 3)
						}
						var bias []float32
						if withBias {
							bias = make([]float32, i+5)
							for p := range bias {
								bias[p] = float32((p*3+2)%5 - 2)
							}
						}
						want := make([]float32, (i+5)*N)
						got := make([]float32, (i+5)*N)
						tap5x16ARef(X, W, want, bias, i, j, Cdim, K, dil, xpLen, N)
						conv1dTap5x16F32AsmARM64(X, W, got, bias, i, j, Cdim, K, dil, xpLen, N)
						for p := range want {
							if got[p] != want[p] {
								t.Fatalf("integer K=%d dil=%d bias=%v i=%d j=%d mismatch at %d: got=%v want=%v",
									K, dil, withBias, i, j, p, got[p], want[p])
							}
						}
					}
				}
			}
		}
	}

	// 随机浮点：FMA 与两次舍入会有小误差，做相对容差检查。
	rng := rand.New(rand.NewSource(7))
	for _, K := range []int{3, 7, 11} {
		Cdim, xpLen, N, i, j, dil := 7, 96, 64, 2, 16, 1
		X := make([]float32, Cdim*xpLen+64)
		W := make([]float32, (i+5)*Cdim*K)
		bias := make([]float32, i+5)
		for p := range X {
			X[p] = float32(rng.NormFloat64())
		}
		for p := range W {
			W[p] = float32(rng.NormFloat64())
		}
		for p := range bias {
			bias[p] = float32(rng.NormFloat64())
		}
		want := make([]float32, (i+5)*N)
		got := make([]float32, (i+5)*N)
		tap5x16ARef(X, W, want, bias, i, j, Cdim, K, dil, xpLen, N)
		conv1dTap5x16F32AsmARM64(X, W, got, bias, i, j, Cdim, K, dil, xpLen, N)
		for p := range want {
			tol := 1e-4 * (1 + math.Abs(float64(want[p])))
			if math.Abs(float64(got[p]-want[p])) > tol {
				t.Fatalf("random K=%d mismatch at %d: got=%v want=%v", K, p, got[p], want[p])
			}
		}
	}
}
