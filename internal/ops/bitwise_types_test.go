package ops

import (
	"reflect"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

func runBitwiseType[T bitwiseNumeric](t *testing.T, a, b, wantAnd, wantOr, wantXor, wantNot []T) {
	t.Helper()
	da := tensor.NewDense[T](tensor.Shape{len(a)}, a)
	db := tensor.NewDense[T](tensor.Shape{len(b)}, b)
	check := func(name string, fn func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error), want []T) {
		out, err := fn(opset18Node(name, 18, nil, 1), []tensor.Tensor{da, db})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got := out[0].(*tensor.Dense[T]).Data(); !reflect.DeepEqual(got, want) {
			t.Fatalf("%s data = %v, want %v", name, got, want)
		}
	}
	check("BitwiseAnd", opBitwiseAnd, wantAnd)
	check("BitwiseOr", opBitwiseOr, wantOr)
	check("BitwiseXor", opBitwiseXor, wantXor)
	out, err := opBitwiseNot(opset18Node("BitwiseNot", 18, nil, 1), []tensor.Tensor{da})
	if err != nil {
		t.Fatalf("BitwiseNot: %v", err)
	}
	if got := out[0].(*tensor.Dense[T]).Data(); !reflect.DeepEqual(got, wantNot) {
		t.Fatalf("BitwiseNot data = %v, want %v", got, wantNot)
	}
}

// TestBitwiseTypeMatrix 验证 BitwiseAnd/Or/Xor/Not 的整数类型矩阵：
// 覆盖全部运行时整型 int8/int16/int32/int64/uint8/uint16/uint32/uint64
// （含负数二进制补码语义），浮点类型保持显式错误，操作数类型不一致时报错。
func TestBitwiseTypeMatrix(t *testing.T) {

	t.Run("int8", func(t *testing.T) {
		runBitwiseType(t,
			[]int8{-1, -128, 15, 112, 51},
			[]int8{15, 127, 51, 15, 15},
			[]int8{15, 0, 3, 0, 3},
			[]int8{-1, -1, 63, 127, 63},
			[]int8{-16, -1, 60, 127, 60},
			[]int8{0, 127, -16, -113, -52},
		)
	})

	t.Run("int16", func(t *testing.T) {
		runBitwiseType(t,
			[]int16{-1, 3855, -300, 32767},
			[]int16{255, 3855, 255, 32767},
			[]int16{255, 3855, 212, 32767},
			[]int16{-1, 3855, -257, 32767},
			[]int16{-256, 0, -469, 0},
			[]int16{0, -3856, 299, -32768},
		)
	})

	t.Run("int32", func(t *testing.T) {
		runBitwiseType(t,
			[]int32{-1, 0x0F0F0F0F, -123456},
			[]int32{0x00FF00FF, 0x0F0F0F0F, 0x00FF00FF},
			[]int32{16711935, 252645135, 16646336},
			[]int32{-1, 252645135, -57857},
			[]int32{-16711936, 0, -16704193},
			[]int32{0, -252645136, 123455},
		)
	})

	t.Run("int64", func(t *testing.T) {
		runBitwiseType(t,
			[]int64{-1, 0, 1099511627776, 1099511631631},
			[]int64{15, 15, 0, 1099511628031},
			[]int64{15, 0, 0, 1099511627791},
			[]int64{-1, 15, 1099511627776, 1099511631871},
			[]int64{-16, 15, 1099511627776, 4080},
			[]int64{0, -1, -1099511627777, -1099511631632},
		)
	})

	t.Run("uint8", func(t *testing.T) {
		runBitwiseType(t,
			[]uint8{15, 255, 128, 51},
			[]uint8{51, 15, 127, 15},
			[]uint8{3, 15, 0, 3},
			[]uint8{63, 255, 255, 63},
			[]uint8{60, 240, 255, 60},
			[]uint8{240, 0, 127, 204},
		)
	})

	t.Run("uint16", func(t *testing.T) {
		runBitwiseType(t,
			[]uint16{3855, 65535, 32768, 4660},
			[]uint16{255, 3855, 32767, 255},
			[]uint16{15, 3855, 0, 52},
			[]uint16{4095, 65535, 65535, 4863},
			[]uint16{4080, 61680, 65535, 4811},
			[]uint16{61680, 0, 32767, 60875},
		)
	})

	t.Run("uint32", func(t *testing.T) {
		runBitwiseType(t,
			[]uint32{18, 4294967295, 2147483648, 305419896},
			[]uint32{15, 65535, 2147483647, 16711935},
			[]uint32{2, 65535, 0, 3407992},
			[]uint32{31, 4294967295, 4294967295, 318723839},
			[]uint32{29, 4294901760, 4294967295, 315315847},
			[]uint32{4294967277, 0, 2147483647, 3989547399},
		)
	})

	t.Run("uint64", func(t *testing.T) {
		runBitwiseType(t,
			[]uint64{15, 9223372036854775808, 18446744073709551615, 81985529216486895},
			[]uint64{51, 9223372036854775808, 1085102592571150095, 71777214294589695},
			[]uint64{3, 9223372036854775808, 1085102592571150095, 9852066577711343},
			[]uint64{63, 9223372036854775808, 18446744073709551615, 143910676933365247},
			[]uint64{60, 0, 17361641481138401520, 134058610355653904},
			[]uint64{18446744073709551600, 9223372036854775807, 0, 18364758544493064720},
		)
	})

	t.Run("unsupported_float_and_type_mismatch", func(t *testing.T) {
		fa := opset18FloatTensor(tensor.Shape{2}, 1, 2)
		fb := opset18FloatTensor(tensor.Shape{2}, 3, 4)
		ops := []struct {
			name string
			fn   func(*ir.Node, []tensor.Tensor) ([]tensor.Tensor, error)
		}{
			{"BitwiseAnd", opBitwiseAnd},
			{"BitwiseOr", opBitwiseOr},
			{"BitwiseXor", opBitwiseXor},
		}
		for _, o := range ops {
			if _, err := o.fn(opset18Node(o.name, 18, nil, 1), []tensor.Tensor{fa, fb}); err == nil {
				t.Fatalf("%s f32: expected explicit error", o.name)
			}
		}
		if _, err := opBitwiseNot(opset18Node("BitwiseNot", 18, nil, 1), []tensor.Tensor{fa}); err == nil {
			t.Fatal("BitwiseNot f32: expected explicit error")
		}
		a := tensor.NewDense[int8](tensor.Shape{2}, []int8{1, 2})
		b := tensor.NewDense[int32](tensor.Shape{2}, []int32{1, 2})
		if _, err := opBitwiseAnd(opset18Node("BitwiseAnd", 18, nil, 1), []tensor.Tensor{a, b}); err == nil {
			t.Fatal("BitwiseAnd int8/int32 mismatch: expected error")
		}
	})
}
