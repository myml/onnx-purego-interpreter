//go:build arm64

package ops

//go:noescape
func conv1dTap5x16F32AsmARM64(X, W, C, bias []float32, i, j, Cdim, K, dilation, xpLen, N int)
