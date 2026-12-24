//go:build goexperiment.simd && amd64

package ops

import "simd/archsimd"

// simdCPUAvailable 报告当前 CPU 是否支持本包 SIMD 微内核所需的 AVX2+FMA。
// 本实现只使用 256-bit 的 Float32x8（不使用 Float32x16/AVX-512），因此
// N150（AVX2+FMA、无 AVX-512）返回 true；不支持 AVX2/FMA 的 CPU 返回 false，
// 调用方会自动回退到纯 Go 标量内核。
func simdCPUAvailable() bool {
	return archsimd.X86.AVX2() && archsimd.X86.FMA()
}
