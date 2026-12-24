package ops

import (
	"fmt"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// validateGroupNormalization 校验 GroupNormalization 的形态/类型/num_groups 与版本语义：
//   - X 仅实现 float32；scale/bias 必须为 float32 且与 X 类型一致（否则显式报错）；
//   - X 至少 2 维（N, C, ...），C > 0，num_groups 必填且 > 0，C 必须能被 num_groups 整除；
//   - opset 18-20：scale/bias 形状必须为 [num_groups]；
//   - opset 21+：scale/bias 形状必须为 [C]；stash_type 属性自 opset 21 引入，
//     当前仅支持 stash_type=1（float32 stash），其它值显式报错；
//   - 未知版本（0）兼容旧测试：scale/bias 可为 [num_groups] 或 [C]。
func validateGroupNormalization(node *ir.Node, inputs []tensor.Tensor) (*tensor.Dense[float32], *tensor.Dense[float32], *tensor.Dense[float32], int, float64, error) {
	fail := func(format string, args ...any) (*tensor.Dense[float32], *tensor.Dense[float32], *tensor.Dense[float32], int, float64, error) {
		return nil, nil, nil, 0, 0, fmt.Errorf("GroupNormalization: "+format, args...)
	}
	if len(inputs) < 3 || inputs[0] == nil || inputs[1] == nil || inputs[2] == nil {
		return fail("expected 3 inputs (X, scale, bias)")
	}
	x, ok := inputs[0].(*tensor.Dense[float32])
	if !ok {
		return fail("unsupported X type %T (only float32 is implemented)", inputs[0])
	}
	scale, ok := inputs[1].(*tensor.Dense[float32])
	if !ok {
		return fail("scale type %T must match X type float32", inputs[1])
	}
	bias, ok := inputs[2].(*tensor.Dense[float32])
	if !ok {
		return fail("bias type %T must match X type float32", inputs[2])
	}
	if _, has := node.Attrs["num_groups"]; !has {
		return fail("missing required attribute num_groups")
	}
	numGroups := int(node.GetAttrInt("num_groups", 1))
	if numGroups <= 0 {
		return fail("num_groups=%d must be positive", numGroups)
	}
	shape := x.Shape()
	if shape.NDim() < 2 {
		return fail("X rank %d must be >= 2 (N, C, ...)", shape.NDim())
	}
	N, C := shape[0], shape[1]
	_ = N
	if C <= 0 {
		return fail("channel dimension C=%d must be positive", C)
	}
	if C%numGroups != 0 {
		return fail("channel count C=%d is not divisible by num_groups=%d", C, numGroups)
	}
	version := node.OpsetVersion
	checkShape := func(t *tensor.Dense[float32], name string) error {
		sh := t.Shape()
		if sh.NDim() != 1 {
			return fmt.Errorf("%s must be 1-D with shape [num_groups] or [C], got %v", name, sh)
		}
		switch {
		case version > 0 && version < 21:
			if sh[0] != numGroups {
				return fmt.Errorf("opset %d requires %s shape [%d] (num_groups), got %v", version, name, numGroups, sh)
			}
		case version >= 21:
			if sh[0] != C {
				return fmt.Errorf("opset %d requires %s shape [%d] (channels), got %v", version, name, C, sh)
			}
		default:
			if sh[0] != numGroups && sh[0] != C {
				return fmt.Errorf("%s length %d must be num_groups (%d) or channels (%d)", name, sh[0], numGroups, C)
			}
		}
		return nil
	}
	if err := checkShape(scale, "scale"); err != nil {
		return fail("%v", err)
	}
	if err := checkShape(bias, "bias"); err != nil {
		return fail("%v", err)
	}
	if !scale.Shape().Equal(bias.Shape()) {
		return fail("scale shape %v and bias shape %v must match", scale.Shape(), bias.Shape())
	}
	if _, hasStash := node.Attrs["stash_type"]; hasStash {
		if version > 0 && version < 21 {
			return fail("stash_type attribute requires opset >= 21")
		}
		st := int(node.GetAttrInt("stash_type", 1))
		if st != 1 {
			return fail("stash_type=%d is not supported (only 1/float32 stash is implemented)", st)
		}
	}
	epsilon := float64(node.GetAttrFloat("epsilon", 1e-5))
	return x, scale, bias, numGroups, epsilon, nil
}
