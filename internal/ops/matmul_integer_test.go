package ops

import (
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// TestMatMulInteger 校验 uint8/int8 输入、标量零点和 INT32 输出。
func TestMatMulInteger(t *testing.T) {
	a := tensor.NewDense[uint8](tensor.Shape{2, 3}, []uint8{10, 20, 30, 40, 50, 60})
	b := tensor.NewDense[uint8](tensor.Shape{3, 2}, []uint8{1, 2, 3, 4, 5, 6})
	azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{5})
	bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{2})

	out, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
	if err != nil {
		t.Fatal(err)
	}
	got := out[0].(*tensor.Dense[int32])
	if !got.Shape().Equal(tensor.Shape{2, 2}) {
		t.Fatalf("MatMulInteger shape: got %v, want [2 2]", got.Shape())
	}
	if got.DType() != tensor.DTypeInt32 {
		t.Fatalf("MatMulInteger dtype: got %v, want int32", got.DType())
	}
	// (10-5)*(1-2)+(20-5)*(3-2)+(30-5)*(5-2) = -5+15+75 = 85
	// (10-5)*(2-2)+(20-5)*(4-2)+(30-5)*(6-2) = 0+30+100 = 130
	// 第二行：35*(-1)+45*1+55*3 = 175；35*0+45*2+55*4 = 310
	assertInt32Data(t, "MatMulInteger", got.Data(), []int32{85, 130, 175, 310})

	// 3-D A × 2-D B：只做批量展平，B 复用。
	a3 := tensor.NewDense[int8](tensor.Shape{1, 2, 2}, []int8{1, 2, 3, 4})
	b3 := tensor.NewDense[int8](tensor.Shape{2, 2}, []int8{1, 0, 0, 1})
	out3, err := opMatMulInteger(nil, []tensor.Tensor{a3, b3})
	if err != nil {
		t.Fatal(err)
	}
	got3 := out3[0].(*tensor.Dense[int32])
	if !got3.Shape().Equal(tensor.Shape{1, 2, 2}) {
		t.Fatalf("MatMulInteger 3D shape: got %v, want [1 2 2]", got3.Shape())
	}
	assertInt32Data(t, "MatMulInteger 3D", got3.Data(), []int32{1, 2, 3, 4})
}

// TestMatMulIntegerErrors 校验形状不匹配、非标量零点和混合类型会明确报错。
func TestMatMulIntegerErrors(t *testing.T) {
	a := tensor.NewDense[uint8](tensor.Shape{2, 3}, []uint8{1, 2, 3, 4, 5, 6})
	badB := tensor.NewDense[uint8](tensor.Shape{2, 2}, []uint8{1, 2, 3, 4})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, badB}); err == nil {
		t.Fatal("expected error for inner dimension mismatch")
	}
	b := tensor.NewDense[uint8](tensor.Shape{3, 2}, []uint8{1, 2, 3, 4, 5, 6})
	badZP := tensor.NewDense[uint8](tensor.Shape{2}, []uint8{1, 2})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, b, badZP}); err == nil {
		t.Fatal("expected error for non-scalar zero point")
	}
	wrongB := tensor.NewDense[int8](tensor.Shape{3, 2}, []int8{1, 2, 3, 4, 5, 6})
	if _, err := opMatMulInteger(nil, []tensor.Tensor{a, wrongB}); err == nil {
		t.Fatal("expected error for mixed input types")
	}
}

// lcgU8 生成确定性 uint8 测试数据（避免依赖 rand 版本/种子差异）。
func lcgU8(n int, seed uint32) []uint8 {
	out := make([]uint8, n)
	s := seed
	for i := range out {
		s = s*1664525 + 1013904223
		out[i] = uint8(s >> 24)
	}
	return out
}

// lcgI8 生成确定性 int8 测试数据。
func lcgI8(n int, seed uint32) []int8 {
	u := lcgU8(n, seed)
	out := make([]int8, n)
	for i := range u {
		out[i] = int8(u[i])
	}
	return out
}

// refMatMulIntegerU8 是 uint8 标量零点的逐项参考实现（int64 中间量，按 int32 输出累加）。
func refMatMulIntegerU8(a, b []uint8, m, k, n int, aZP, bZP int64) []int32 {
	out := make([]int32, m*n)
	for row := 0; row < m; row++ {
		for kk := 0; kk < k; kk++ {
			av := int64(a[row*k+kk]) - aZP
			for col := 0; col < n; col++ {
				out[row*n+col] += int32(av * (int64(b[kk*n+col]) - bZP))
			}
		}
	}
	return out
}

// refMatMulIntegerI8 是 int8 标量零点的逐项参考实现。
func refMatMulIntegerI8(a, b []int8, m, k, n int, aZP, bZP int64) []int32 {
	out := make([]int32, m*n)
	for row := 0; row < m; row++ {
		for kk := 0; kk < k; kk++ {
			av := int64(a[row*k+kk]) - aZP
			for col := 0; col < n; col++ {
				out[row*n+col] += int32(av * (int64(b[kk*n+col]) - bZP))
			}
		}
	}
	return out
}

// TestMatMulIntegerKernelAgainstReference 覆盖 uint8/int8、非零零点、N 非 8 倍数/小于 8、
// 3-D A 以及触发并行阈值的大形状；结果必须与逐项参考实现逐位一致。
func TestMatMulIntegerKernelAgainstReference(t *testing.T) {
	cases := []struct {
		name     string
		m, k, n  int
		aZP, bZP uint8
		parallel bool // 仅作说明（按 work 阈值决定）
	}{
		{"1x1x1", 1, 1, 1, 0, 0, false},
		{"3x5x7 zp", 3, 5, 7, 128, 128, false},
		{"7x16x13 azp0", 7, 16, 13, 0, 128, false},
		{"5x9x3", 5, 9, 3, 200, 10, false},
		{"tail n=8", 2, 4, 8, 120, 130, false},
		{"tail n=9", 2, 4, 9, 120, 130, false},
		{"zero zp", 4, 8, 17, 0, 0, false},
		{"large parallel", 64, 128, 256, 120, 130, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a := tensor.NewDense[uint8](tensor.Shape{tc.m, tc.k}, lcgU8(tc.m*tc.k, 0x1234))
			b := tensor.NewDense[uint8](tensor.Shape{tc.k, tc.n}, lcgU8(tc.k*tc.n, 0x9e37))
			azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{tc.aZP})
			bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{tc.bZP})
			gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
			if err != nil {
				t.Fatalf("MatMulInteger: %v", err)
			}
			got := gotT[0].(*tensor.Dense[int32])
			want := refMatMulIntegerU8(a.Data(), b.Data(), tc.m, tc.k, tc.n, int64(tc.aZP), int64(tc.bZP))
			if !got.Shape().Equal(tensor.Shape{tc.m, tc.n}) {
				t.Fatalf("shape = %v, want [%d %d]", got.Shape(), tc.m, tc.n)
			}
			gd := got.Data()
			for i := range want {
				if gd[i] != want[i] {
					t.Fatalf("out[%d] = %d, want %d (row %d col %d)", i, gd[i], want[i], i/tc.n, i%tc.n)
				}
			}
		})
	}

	// int8 输入 + 负零点/负数。
	for _, tc := range []struct {
		name     string
		m, k, n  int
		aZP, bZP int8
	}{
		{"i8 4x7x9", 4, 7, 9, -5, 7},
		{"i8 3x6x2", 3, 6, 2, 0, -128},
		{"i8 parallel", 64, 128, 128, 3, -7}, // 1,048,576 MAC → 并行阈值边界
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := tensor.NewDense[int8](tensor.Shape{tc.m, tc.k}, lcgI8(tc.m*tc.k, 0xabcd))
			b := tensor.NewDense[int8](tensor.Shape{tc.k, tc.n}, lcgI8(tc.k*tc.n, 0x1357))
			azp := tensor.NewDense[int8](tensor.Shape{}, []int8{tc.aZP})
			bzp := tensor.NewDense[int8](tensor.Shape{}, []int8{tc.bZP})
			gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
			if err != nil {
				t.Fatalf("MatMulInteger: %v", err)
			}
			got := gotT[0].(*tensor.Dense[int32])
			want := refMatMulIntegerI8(a.Data(), b.Data(), tc.m, tc.k, tc.n, int64(tc.aZP), int64(tc.bZP))
			gd := got.Data()
			for i := range want {
				if gd[i] != want[i] {
					t.Fatalf("out[%d] = %d, want %d", i, gd[i], want[i])
				}
			}
		})
	}

	// 3-D A × 2-D B + 零点的批量展平。
	t.Run("3d batch with zp", func(t *testing.T) {
		shape := tensor.Shape{2, 3, 5}
		a := tensor.NewDense[uint8](shape, lcgU8(shape.Size(), 0x42))
		b := tensor.NewDense[uint8](tensor.Shape{5, 7}, lcgU8(35, 0x77))
		azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{120})
		bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{130})
		gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
		if err != nil {
			t.Fatal(err)
		}
		got := gotT[0].(*tensor.Dense[int32])
		if !got.Shape().Equal(tensor.Shape{2, 3, 7}) {
			t.Fatalf("shape = %v, want [2 3 7]", got.Shape())
		}
		want := refMatMulIntegerU8(a.Data(), b.Data(), 6, 5, 7, 120, 130)
		gd := got.Data()
		for i := range want {
			if gd[i] != want[i] {
				t.Fatalf("out[%d] = %d, want %d", i, gd[i], want[i])
			}
		}
	})
}

// TestMatMulIntegerConfigParallelToggle 验证 RegisterAll 注册的 MatMulInteger 遵循
// KernelConfig.UseParallelOps=false（走串行）且结果与并行/参考实现一致。
func TestMatMulIntegerConfigParallelToggle(t *testing.T) {
	a := tensor.NewDense[uint8](tensor.Shape{32, 64}, lcgU8(32*64, 0x1111))
	b := tensor.NewDense[uint8](tensor.Shape{64, 96}, lcgU8(64*96, 0x2222))
	azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{111})
	bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{123})
	want := refMatMulIntegerU8(a.Data(), b.Data(), 32, 64, 96, 111, 123)

	for _, parallel := range []bool{true, false} {
		kc := DefaultKernelConfig()
		kc.UseParallelOps = parallel
		r := NewRegistry()
		RegisterAll(r, kc)
		fn := r.Lookup("MatMulInteger")
		if fn == nil {
			t.Fatal("MatMulInteger not registered")
		}
		out, err := fn(nil, []tensor.Tensor{a, b, azp, bzp})
		if err != nil {
			t.Fatalf("parallel=%v: %v", parallel, err)
		}
		gd := out[0].(*tensor.Dense[int32]).Data()
		for i := range want {
			if gd[i] != want[i] {
				t.Fatalf("parallel=%v out[%d] = %d, want %d", parallel, i, gd[i], want[i])
			}
		}
	}
}

// TestMatMulIntegerSmallMTiledAndSIMD 覆盖小 M 列切块（纯 Go 回退）与 uint8 SIMD 路径
// （GOEXPERIMENT=simd 构建时生效；默认构建自动回退到纯 Go，二者都必须与逐项参考逐位一致）。
func TestMatMulIntegerSmallMTiledAndSIMD(t *testing.T) {
	cases := []struct {
		name    string
		m, k, n int
		aZP     uint8
		bZP     uint8
	}{
		{"37x64x512-azp77-bzp121", 37, 64, 512, 77, 121}, // 小 M 列切块 / SIMD 4 行组
		{"5x512x512-tail", 5, 512, 512, 0, 128},          // 4+1 行尾部
		{"37x64x500-not16", 37, 64, 500, 255, 255},       // N 非 16 倍数：SIMD 跳过，纯 Go 列切块
		{"64x32x512-full", 64, 32, 512, 200, 50},         // M 为 4 倍数、无尾部
		{"37x64x512-azp0-bzp0", 37, 64, 512, 0, 0},       // 零点为 0
		{"37x64x512-azp255-bzp255", 37, 64, 512, 255, 255},
	}
	for _, c := range cases {
		t.Run("u8/"+c.name, func(t *testing.T) {
			a := tensor.NewDense[uint8](tensor.Shape{c.m, c.k}, lcgU8(c.m*c.k, 0x3101))
			b := tensor.NewDense[uint8](tensor.Shape{c.k, c.n}, lcgU8(c.k*c.n, 0x3202))
			azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{c.aZP})
			bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{c.bZP})
			want := refMatMulIntegerU8(a.Data(), b.Data(), c.m, c.k, c.n, int64(c.aZP), int64(c.bZP))
			gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
			if err != nil {
				t.Fatalf("opMatMulInteger: %v", err)
			}
			got := gotT[0].(*tensor.Dense[int32]).Data()
			if len(got) != len(want) {
				t.Fatalf("len = %d, want %d", len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("out[%d] = %d, want %d", i, got[i], want[i])
				}
			}
		})
		t.Run("i8/"+c.name, func(t *testing.T) {
			// int8 不走 SIMD；验证小 M 列切块纯 Go 路径与参考一致。
			a := tensor.NewDense[int8](tensor.Shape{c.m, c.k}, lcgI8(c.m*c.k, 0x3303))
			b := tensor.NewDense[int8](tensor.Shape{c.k, c.n}, lcgI8(c.k*c.n, 0x3404))
			azp := tensor.NewDense[int8](tensor.Shape{}, []int8{int8(c.aZP)})
			bzp := tensor.NewDense[int8](tensor.Shape{}, []int8{int8(c.bZP)})
			want := refMatMulIntegerI8(a.Data(), b.Data(), c.m, c.k, c.n, int64(int8(c.aZP)), int64(int8(c.bZP)))
			gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
			if err != nil {
				t.Fatalf("opMatMulInteger: %v", err)
			}
			got := gotT[0].(*tensor.Dense[int32]).Data()
			if len(got) != len(want) {
				t.Fatalf("len = %d, want %d", len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("out[%d] = %d, want %d", i, got[i], want[i])
				}
			}
		})
	}
}

// TestMatMulIntegerTiledSIMDConfigParallel 验证小 M 大形状在 KernelConfig 并行开/关下
// （uint8：SIMD/纯 Go；int8：纯 Go 列切块）结果一致，并尊重 UseParallelOps=false。
func TestMatMulIntegerTiledSIMDConfigParallel(t *testing.T) {
	const m, k, n = 37, 64, 512
	u8a := tensor.NewDense[uint8](tensor.Shape{m, k}, lcgU8(m*k, 0x4101))
	u8b := tensor.NewDense[uint8](tensor.Shape{k, n}, lcgU8(k*n, 0x4202))
	u8azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{77})
	u8bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{121})
	wantU8 := refMatMulIntegerU8(u8a.Data(), u8b.Data(), m, k, n, 77, 121)

	i8a := tensor.NewDense[int8](tensor.Shape{m, k}, lcgI8(m*k, 0x4303))
	i8b := tensor.NewDense[int8](tensor.Shape{k, n}, lcgI8(k*n, 0x4404))
	i8azp := tensor.NewDense[int8](tensor.Shape{}, []int8{-77})
	i8bzp := tensor.NewDense[int8](tensor.Shape{}, []int8{121})
	wantI8 := refMatMulIntegerI8(i8a.Data(), i8b.Data(), m, k, n, -77, 121)

	for _, parallel := range []bool{true, false} {
		kc := DefaultKernelConfig()
		kc.UseParallelOps = parallel
		r := NewRegistry()
		RegisterAll(r, kc)
		fn := r.Lookup("MatMulInteger")
		if fn == nil {
			t.Fatal("MatMulInteger not registered")
		}
		for _, tc := range []struct {
			name string
			args []tensor.Tensor
			want []int32
		}{
			{"u8", []tensor.Tensor{u8a, u8b, u8azp, u8bzp}, wantU8},
			{"i8", []tensor.Tensor{i8a, i8b, i8azp, i8bzp}, wantI8},
		} {
			out, err := fn(nil, tc.args)
			if err != nil {
				t.Fatalf("parallel=%v %s: %v", parallel, tc.name, err)
			}
			gd := out[0].(*tensor.Dense[int32]).Data()
			for i := range tc.want {
				if gd[i] != tc.want[i] {
					t.Fatalf("parallel=%v %s out[%d] = %d, want %d", parallel, tc.name, i, gd[i], tc.want[i])
				}
			}
		}
	}
}

// TestMatMulIntegerSIMDBlockedAndTail 覆盖：
//   - 普通层 4 行尾部 1/2/3 行（SIMD 1 行内核，逐行）；
//   - 大 B（>1MB）按列块流水打包路径（类似 ctc_lo），含 n%16==0 与 n%16!=0 两种列尾；
//
// 结果均与逐项参考逐位一致（默认构建自动走纯 Go 回退）。
func TestMatMulIntegerSIMDBlockedAndTail(t *testing.T) {
	cases := []struct {
		name    string
		m, k, n int
		aZP     uint8
		bZP     uint8
	}{
		{"tail3-full-smallB", 39, 64, 512, 77, 121},         // 39=9*4+3；B=32KB
		{"tail2-full-smallB", 6, 512, 512, 0, 128},          // 6=4+2；B=256KB
		{"tail1-full-smallB", 5, 512, 512, 255, 255},        // 5=4+1；B=256KB
		{"tail3-full-b1MB", 39, 256, 4096, 200, 33},         // B=1MB 整块边界；39=9*4+3
		{"blocked-n16", 5, 256, 16400, 77, 121},             // B=4.0MB>1MB；n%16==0；8 块；4+1 尾行
		{"blocked-n16tail", 5, 256, 16385, 0, 128},          // n%16==1；块流水 + 末列纯 Go
		{"blocked-n16tail-azp255", 6, 256, 16385, 255, 255}, // 6=4+2 尾行；n%16==1
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a := tensor.NewDense[uint8](tensor.Shape{c.m, c.k}, lcgU8(c.m*c.k, 0x5101))
			b := tensor.NewDense[uint8](tensor.Shape{c.k, c.n}, lcgU8(c.k*c.n, 0x5202))
			azp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{c.aZP})
			bzp := tensor.NewDense[uint8](tensor.Shape{}, []uint8{c.bZP})
			want := refMatMulIntegerU8(a.Data(), b.Data(), c.m, c.k, c.n, int64(c.aZP), int64(c.bZP))
			gotT, err := opMatMulInteger(nil, []tensor.Tensor{a, b, azp, bzp})
			if err != nil {
				t.Fatalf("opMatMulInteger: %v", err)
			}
			got := gotT[0].(*tensor.Dense[int32]).Data()
			if len(got) != len(want) {
				t.Fatalf("len = %d, want %d", len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("out[%d] = %d, want %d", i, got[i], want[i])
				}
			}
		})
	}
}
