package onnx

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

// 本文件验证 UseSIMD 配置经由 onnx.KernelConfig -> toInternal -> 内部 KernelConfig
// 正确传递，并在会话级别验证：默认配置与 UseSIMD=false 在浮点重排容差内一致。
// 默认构建 / 不支持 AVX2 的 CPU 上两者完全相同；GOEXPERIMENT=simd 且 AVX2+FMA
// 可用时默认配置走 SIMD（FMA 重排导致结果有 ~1e-6~1e-5 级别差异）。

func TestKernelConfigUseSIMDPropagation(t *testing.T) {
	kc := DefaultKernelConfig()
	if !kc.UseSIMD {
		t.Fatal("DefaultKernelConfig().UseSIMD 应为 true")
	}
	off := DefaultKernelConfig()
	off.UseSIMD = false
	internal := off.toInternal()
	if internal.UseSIMD {
		t.Fatal("toInternal() 未传递 UseSIMD=false")
	}
	if internal.SIMDEnabled() {
		t.Fatal("UseSIMD=false 时内部 SIMDEnabled() 应为 false")
	}
	if kc.toInternal().UseSIMD != true {
		t.Fatal("toInternal() 未传递 UseSIMD=true")
	}
}

func TestKernelConfigUseSIMDTolerance(t *testing.T) {
	models := []struct {
		name string
		tol  float64
	}{
		{"matmul_2d", 1e-5},
		{"gemm_bias", 1e-5},
		{"conv2d", 1e-4},
		{"conv_relu_pool", 1e-4},
		{"mlp_small", 1e-3},
	}
	for _, m := range models {
		t.Run(m.name, func(t *testing.T) {
			caseDir := filepath.Join(testdataDir, "ops", m.name)
			modelPath := filepath.Join(caseDir, "model.onnx")
			modelBytes, err := os.ReadFile(modelPath)
			if err != nil {
				t.Skipf("model not found: %s", modelPath)
				return
			}
			sessOn, err := NewSession(modelBytes) // 默认：UseSIMD=true
			if err != nil {
				t.Fatalf("NewSession (default): %v", err)
			}
			kcOff := DefaultKernelConfig()
			kcOff.UseSIMD = false
			sessOff, err := NewSessionWithOptions(modelBytes, WithKernelConfig(kcOff))
			if err != nil {
				t.Fatalf("NewSession (UseSIMD=false): %v", err)
			}
			inputs, err := loadInputs(caseDir)
			if err != nil || len(inputs) == 0 {
				t.Skipf("cannot load test inputs: %v", err)
				return
			}
			outOn, err := sessOn.RunWithNames(inputs)
			if err != nil {
				t.Fatalf("Run (default): %v", err)
			}
			inputs2, _ := loadInputs(caseDir)
			outOff, err := sessOff.RunWithNames(inputs2)
			if err != nil {
				t.Fatalf("Run (UseSIMD=false): %v", err)
			}
			for name, tOn := range outOn {
				tOff, ok := outOff[name]
				if !ok {
					continue
				}
				dOn, err1 := tensorToFloat32(tOn)
				dOff, err2 := tensorToFloat32(tOff)
				if err1 != nil || err2 != nil || len(dOn) != len(dOff) {
					continue
				}
				maxDiff := 0.0
				for i := range dOn {
					if diff := math.Abs(float64(dOn[i] - dOff[i])); diff > maxDiff {
						maxDiff = diff
					}
				}
				t.Logf("%s %q: default vs UseSIMD=false max_diff=%.6e (tol=%.1e)", m.name, name, maxDiff, m.tol)
				if maxDiff > m.tol {
					t.Errorf("max diff %.6e exceeds tolerance %.1e", maxDiff, m.tol)
				}
			}
		})
	}
}
