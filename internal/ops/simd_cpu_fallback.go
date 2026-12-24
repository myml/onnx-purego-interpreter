//go:build !goexperiment.simd || !amd64

package ops

// simdCPUAvailable 在未启用 GOEXPERIMENT=simd 或非 amd64 构建中恒为 false，
// 从而保证默认构建（以及 windows/darwin/arm 等平台）始终使用纯 Go 标量内核。
func simdCPUAvailable() bool { return false }
