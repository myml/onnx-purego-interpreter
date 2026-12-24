package ops

import (
	"fmt"
	"math"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// GatherElements
func opGatherElements(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	axis := int(node.GetAttrInt("axis", 0))
	idxT := inputs[1].(*tensor.Dense[int64])
	idxData := idxT.Data()
	idxShape := idxT.Shape()

	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	case *tensor.Dense[float64]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	case *tensor.Dense[int32]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	case *tensor.Dense[int64]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	case *tensor.Dense[uint8]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	case *tensor.Dense[int8]:
		return []tensor.Tensor{gatherElementsDense(dt, idxData, idxShape, axis)}, nil
	default:
		return nil, fmt.Errorf("GatherElements: unsupported type %T", inputs[0])
	}
}

func gatherElementsDense[T tensor.Numeric](data *tensor.Dense[T], indices []int64, idxShape tensor.Shape, axis int) *tensor.Dense[T] {
	srcShape := data.Shape()
	ndim := srcShape.NDim()
	if axis < 0 {
		axis += ndim
	}
	src := data.Data()
	out := make([]T, idxShape.Size())
	srcStrides := tensor.Strides(srcShape)
	idxStrides := tensor.Strides(idxShape)

	for i := 0; i < len(out); i++ {
		srcIdx := 0
		rem := i
		for d := 0; d < ndim; d++ {
			coord := rem / idxStrides[d]
			rem %= idxStrides[d]
			if d == axis {
				idx := int(indices[i])
				if idx < 0 {
					idx += srcShape[d]
				}
				srcIdx += idx * srcStrides[d]
			} else {
				srcIdx += coord * srcStrides[d]
			}
		}
		out[i] = src[srcIdx]
	}
	return tensor.NewDense[T](idxShape.Clone(), out)
}

// Resize (nearest + linear)
func opResize(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	mode := node.GetAttrString("mode", "nearest")
	// Resize-10 没有 coordinate_transformation_mode（隐式 asymmetric）；11+ 默认 half_pixel。
	defaultCoordMode := "half_pixel"
	if node.OpsetVersion > 0 && node.OpsetVersion <= 10 {
		defaultCoordMode = "asymmetric"
	}
	coordMode := node.GetAttrString("coordinate_transformation_mode", defaultCoordMode)
	nearestMode := node.GetAttrString("nearest_mode", "round_prefer_floor")
	cubicCoeffA := float64(node.GetAttrFloat("cubic_coeff_a", -0.75))
	if node.OpsetVersion > 0 && node.OpsetVersion <= 10 {
		// Resize-10 没有 nearest_mode 属性：nearest 行为等价于 floor 采样
		// （coordinate_transformation_mode 也隐式为 asymmetric）。
		nearestMode = "floor"
	} else if mode == "nearest" {
		switch nearestMode {
		case "round_prefer_floor", "round_prefer_ceil", "floor", "ceil":
		default:
			return nil, fmt.Errorf("Resize: invalid nearest_mode %q", nearestMode)
		}
	}

	// cubic 自 Resize-11 引入；Resize-10 仅支持 nearest/linear。
	if mode == "cubic" && node.OpsetVersion > 0 && node.OpsetVersion <= 10 {
		return nil, fmt.Errorf("Resize: cubic mode requires opset >= 11")
	}
	// exclude_outside 自 Resize-11 引入；旧版本忽略该属性；未知版本按存在处理。
	excludeOutside := false
	if node.OpsetVersion <= 0 || node.OpsetVersion >= 11 {
		excludeOutside = node.GetAttrInt("exclude_outside", 0) != 0
	}
	// tf_crop_and_resize 自 Resize-11 引入；需要非空 roi 输入。
	var roi []float64
	if coordMode == "tf_crop_and_resize" {
		if node.OpsetVersion > 0 && node.OpsetVersion < 11 {
			return nil, fmt.Errorf("Resize: coordinate_transformation_mode=tf_crop_and_resize requires opset >= 11")
		}
		if len(inputs) > 1 && inputs[1] != nil {
			switch rt := inputs[1].(type) {
			case *tensor.Dense[float32]:
				for _, v := range rt.Data() {
					roi = append(roi, float64(v))
				}
			case *tensor.Dense[float64]:
				roi = append(roi, rt.Data()...)
			default:
				return nil, fmt.Errorf("Resize: roi input must be float32/float64, got %T", inputs[1])
			}
		}
		if len(roi) == 0 {
			return nil, fmt.Errorf("Resize: coordinate_transformation_mode=tf_crop_and_resize requires a non-empty roi input")
		}
	}
	extrapolationValue := float64(node.GetAttrFloat("extrapolation_value", 0))
	switch coordMode {
	case "asymmetric", "align_corners", "half_pixel", "pytorch_half_pixel", "tf_crop_and_resize":
	case "half_pixel_symmetric":
		// half_pixel_symmetric 自 Resize-19 引入；v18 及更早版本明确版本冲突。
		if node.OpsetVersion > 0 && node.OpsetVersion < 19 {
			return nil, fmt.Errorf("Resize: coordinate_transformation_mode=half_pixel_symmetric requires opset >= 19")
		}
	default:
		return nil, fmt.Errorf("Resize: invalid coordinate_transformation_mode %q", coordMode)
	}

	// axes/antialias/keep_aspect_ratio_policy 为 opset 18 新增属性；旧版本忽略它们以保持旧语义。
	newSemantics := node.OpsetVersion <= 0 || node.OpsetVersion >= 18
	axesProvided := false
	var axesAttr []int64
	antialias := false
	keepPolicy := "stretch"
	if newSemantics {
		if _, ok := node.Attrs["axes"]; ok {
			axesProvided = true
			axesAttr = node.GetAttrInts("axes", nil)
		}
		antialias = node.GetAttrInt("antialias", 0) != 0
		keepPolicy = node.GetAttrString("keep_aspect_ratio_policy", "stretch")
	}

	// Resize-10 的输入布局是 (X, scales)；Resize-11+ 是 (X, roi, scales, sizes)。
	var scales []float32
	var sizes []int64
	appendScales := func(v tensor.Tensor) {
		switch sc := v.(type) {
		case *tensor.Dense[float32]:
			if sc.Len() > 0 {
				scales = sc.Data()
			}
		case *tensor.Dense[float64]:
			if sc.Len() > 0 {
				for _, val := range sc.Data() {
					scales = append(scales, float32(val))
				}
			}
		}
	}
	if node.OpsetVersion > 0 && node.OpsetVersion <= 10 {
		if len(inputs) > 1 && inputs[1] != nil {
			appendScales(inputs[1])
		}
		// 兼容旧的非标准 (X, nil, scales) 布局（历史实现按 input[2] 读取 scales）。
		if len(scales) == 0 && len(inputs) > 2 && inputs[2] != nil {
			appendScales(inputs[2])
		}
	} else {
		if len(inputs) > 2 && inputs[2] != nil {
			switch sc := inputs[2].(type) {
			case *tensor.Dense[float32], *tensor.Dense[float64]:
				appendScales(sc)
			case *tensor.Dense[int64]:
				// 兼容部分导出器把 sizes 放在第三个位置的非标准写法。
				if sc.Len() > 0 {
					sizes = sc.Data()
				}
			case *tensor.Dense[int32]:
				if sc.Len() > 0 {
					for _, v := range sc.Data() {
						sizes = append(sizes, int64(v))
					}
				}
			}
		}
		if len(inputs) > 3 && inputs[3] != nil {
			if sz, ok := inputs[3].(*tensor.Dense[int64]); ok && sz.Len() > 0 {
				sizes = sz.Data()
			}
		}
	}

	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		out, err := resizeDenseEx(dt, scales, sizes, roi, extrapolationValue, axesAttr, axesProvided, keepPolicy, antialias, excludeOutside, mode, coordMode, nearestMode, cubicCoeffA)
		if err != nil {
			return nil, err
		}
		return []tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("Resize: unsupported type %T", inputs[0])
	}
}

// resizeDense 是保留给 Upsample（opset <= 9）与历史调用方的兼容入口：
// 等价于无 axes、stretch、无 antialias 的 Resize。无效输入回退为恒等拷贝（旧行为）。
func resizeDense[T tensor.Numeric](t *tensor.Dense[T], scales []float32, sizes []int64, mode, coordMode, nearestMode string, cubicCoeffA float64) *tensor.Dense[T] {
	out, err := resizeDenseEx(t, scales, sizes, nil, 0, nil, false, "stretch", false, false, mode, coordMode, nearestMode, cubicCoeffA)
	if err != nil {
		return t.Clone().(*tensor.Dense[T])
	}
	return out
}

// resizeDenseEx 执行 Resize 的完整语义：
//   - axes（opset 18+）：仅 resample 指定轴；非指定轴保持输入尺寸；
//   - keep_aspect_ratio_policy（仅 sizes 生效）：stretch / not_larger / not_smaller；
//   - antialias（linear/cubic）：按 ONNX 参考实现的可分离滤波核缩放；
//   - 4D NCHW 且 N/C 不变、无 antialias 时沿用既有快速路径；其余 rank/场景走通用 N-D 可分离插值。
func resizeDenseEx[T tensor.Numeric](t *tensor.Dense[T], scales []float32, sizes []int64, roi []float64, extrapolationValue float64, axesAttr []int64, axesProvided bool, keepPolicy string, antialias, excludeOutside bool, mode, coordMode, nearestMode string, cubicCoeffA float64) (*tensor.Dense[T], error) {
	if mode != "nearest" && mode != "linear" && mode != "cubic" {
		return nil, fmt.Errorf("Resize: unsupported mode %q", mode)
	}
	if antialias && mode == "nearest" {
		return nil, fmt.Errorf("Resize: antialias=1 is not supported with mode=nearest")
	}
	shape := t.Shape()
	ndim := shape.NDim()

	// 解析 axes：缺省为全部轴；显式 axes 允许负值，拒绝重复/越界。
	axesList := make([]int, ndim)
	for i := range axesList {
		axesList[i] = i
	}
	if axesProvided {
		axesList = make([]int, 0, len(axesAttr))
		seen := make([]bool, ndim)
		for i, raw := range axesAttr {
			ax := int(raw)
			if ax < 0 {
				ax += ndim
			}
			if ax < 0 || ax >= ndim {
				return nil, fmt.Errorf("Resize: axes[%d]=%d out of range for rank %d", i, raw, ndim)
			}
			if seen[ax] {
				return nil, fmt.Errorf("Resize: duplicate axis %d in axes", ax)
			}
			seen[ax] = true
			axesList = append(axesList, ax)
		}
	}
	expectedLen := len(axesList)
	tfCrop := coordMode == "tf_crop_and_resize"
	// ROI 按轴展开；未在 axes 中的轴默认 [0,1]（不裁剪），与 ONNX 参考实现一致。
	roiStarts := make([]float64, ndim)
	roiEnds := make([]float64, ndim)
	for d := 0; d < ndim; d++ {
		roiEnds[d] = 1
	}
	if tfCrop {
		if len(roi) != 2*expectedLen {
			return nil, fmt.Errorf("Resize: roi has %d elements, want 2*%d (2*len(axes) or 2*rank)", len(roi), expectedLen)
		}
		for i, ax := range axesList {
			roiStarts[ax] = roi[i]
			roiEnds[ax] = roi[expectedLen+i]
		}
	}
	// axisScales[d] 是坐标变换/antialias 使用的重采样比例（非指定轴为 1）。
	// 注意：keep_aspect_ratio_policy 下 outShape 可能经过四舍五入，而坐标变换仍使用
	// 策略计算出的 scale（与 ONNX/ORT 行为一致），因此不能简单用 out/in 代替。
	axisScales := make([]float64, ndim)
	for i := range axisScales {
		axisScales[i] = 1
	}

	outShape := shape.Clone()
	if len(sizes) == expectedLen && len(sizes) > 0 {
		for i := range sizes {
			if sizes[i] < 0 {
				return nil, fmt.Errorf("Resize: sizes[%d]=%d must be non-negative", i, sizes[i])
			}
		}
		if keepPolicy == "" {
			keepPolicy = "stretch"
		}
		switch keepPolicy {
		case "stretch":
			for i, ax := range axesList {
				outShape[ax] = int(sizes[i])
				if shape[ax] > 0 {
					axisScales[ax] = float64(sizes[i]) / float64(shape[ax])
				}
			}
		case "not_larger", "not_smaller":
			if len(axesList) > 0 {
				scale := 0.0
				first := true
				for i, ax := range axesList {
					if shape[ax] <= 0 {
						return nil, fmt.Errorf("Resize: input dimension %d is %d; keep_aspect_ratio_policy requires positive dimensions", ax, shape[ax])
					}
					r := float64(sizes[i]) / float64(shape[ax])
					if first || (keepPolicy == "not_larger" && r < scale) || (keepPolicy == "not_smaller" && r > scale) {
						scale = r
						first = false
					}
				}
				// round_int：四舍五入（half up）；坐标变换使用策略 scale 而非舍入后的 out/in。
				for _, ax := range axesList {
					outShape[ax] = int(math.Floor(scale*float64(shape[ax]) + 0.5))
					axisScales[ax] = scale
				}
			}
		default:
			return nil, fmt.Errorf("Resize: invalid keep_aspect_ratio_policy %q", keepPolicy)
		}
	} else if len(scales) == expectedLen && len(scales) > 0 {
		for i, ax := range axesList {
			outShape[ax] = int(float32(shape[ax]) * scales[i])
			axisScales[ax] = float64(scales[i])
		}
	} else if len(sizes) > 0 || len(scales) > 0 {
		return nil, fmt.Errorf("Resize: scales/sizes length mismatch: len(scales)=%d len(sizes)=%d, want %d (axes=%v)", len(scales), len(sizes), expectedLen, axesList)
	}

	for d, v := range outShape {
		if v < 0 {
			return nil, fmt.Errorf("Resize: computed negative output dimension %d for axis %d", v, d)
		}
	}
	if outShape.Size() == 0 {
		return tensor.NewDense[T](outShape, make([]T, 0)), nil
	}
	if t.Len() == 0 {
		return nil, fmt.Errorf("Resize: cannot resize empty tensor %v to non-empty shape %v", shape, outShape)
	}
	roiIdentity := true
	if tfCrop {
		for d := 0; d < ndim; d++ {
			if math.Abs(roiStarts[d]) > 1e-12 || math.Abs(roiEnds[d]-1) > 1e-12 {
				roiIdentity = false
				break
			}
		}
	}
	changed := tfCrop && !roiIdentity
	if !changed {
		for d := range outShape {
			if outShape[d] != shape[d] || math.Abs(axisScales[d]-1) > 1e-12 {
				changed = true
				break
			}
		}
	}
	if !changed {
		return t.Clone().(*tensor.Dense[T]), nil
	}

	// 快速路径条件：4D NCHW、N/C 不变、无 antialias，且每轴坐标 scale 恰等于 out/in
	// （保证快速路径与显式 scale 的通用路径语义一致；keep_aspect 舍入/小数 scales 走通用路径）。
	scaleMatchesOutIn := true
	for d := 0; d < ndim; d++ {
		var outIn float64 = 1
		if shape[d] != 0 {
			outIn = float64(outShape[d]) / float64(shape[d])
		}
		if math.Abs(axisScales[d]-outIn) > 1e-12 {
			scaleMatchesOutIn = false
			break
		}
	}
	ncSame := ndim == 4 && outShape[0] == shape[0] && outShape[1] == shape[1]
	canFast := ncSame && scaleMatchesOutIn && !excludeOutside && !tfCrop
	switch mode {
	case "nearest":
		if canFast {
			return resizeNearestNCHW(t, outShape, coordMode, nearestMode), nil
		}
		return resizeNearestGeneric(t, outShape, coordMode, nearestMode, axisScales, excludeOutside, roiStarts, roiEnds, extrapolationValue), nil
	case "linear":
		if !antialias && canFast {
			return resizeLinearNCHW(t, outShape, coordMode), nil
		}
	case "cubic":
		if !antialias && canFast {
			return resizeCubicNCHW(t, outShape, coordMode, cubicCoeffA), nil
		}
	}
	return resizeGeneric(t, outShape, mode, coordMode, nearestMode, cubicCoeffA, antialias, excludeOutside, axisScales, roiStarts, roiEnds, extrapolationValue), nil
}

// resizeNearestGeneric 处理非 4D（或 N/C 发生变化的 4D）nearest resize。
func resizeNearestGeneric[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, coordMode, nearestMode string, axisScales []float64, excludeOutside bool, roiStarts, roiEnds []float64, extrapolationValue float64) *tensor.Dense[T] {
	shape := t.Shape()
	ndim := shape.NDim()
	src := t.Data()
	out := make([]T, outShape.Size())
	srcStrides := tensor.Strides(shape)
	outStrides := tensor.Strides(outShape)
	for i := 0; i < len(out); i++ {
		srcIdx := 0
		rem := i
		valid := true
		extrapolated := false
		for d := 0; d < ndim; d++ {
			outCoord := rem / outStrides[d]
			rem %= outStrides[d]
			coord, extrap := resizeInputCoordScaleROI(outCoord, shape[d], outShape[d], axisScales[d], coordMode, roiStarts[d], roiEnds[d])
			if extrap {
				extrapolated = true
				break
			}
			raw := resizeNearestIndexAtCoord(coord, nearestMode)
			if excludeOutside && (raw < 0 || raw >= shape[d]) {
				valid = false
				break
			}
			srcCoord := clampIndex(raw, shape[d])
			srcIdx += srcCoord * srcStrides[d]
		}
		if extrapolated {
			out[i] = T(extrapolationValue)
		} else if valid {
			out[i] = src[srcIdx]
		}
	}
	return tensor.NewDense[T](outShape, out)
}

// finalizeResizeTap 对采样下标做边界处理：普通模式按 ONNX 的 edge padding 夹取；
// exclude_outside=1 时把越界采样点权重置 0 并对剩余权重重新归一化（全越界时权重全 0，结果 0）。
func finalizeResizeTap(rawIdx []int, w []float64, inSize int, excludeOutside bool) resizeTap {
	if excludeOutside {
		sum := 0.0
		for j, idx := range rawIdx {
			if idx < 0 || idx >= inSize {
				w[j] = 0
			} else {
				sum += w[j]
			}
		}
		if sum != 0 {
			for j := range w {
				w[j] /= sum
			}
		}
	}
	idx := make([]int, len(rawIdx))
	for j, v := range rawIdx {
		idx[j] = clampIndex(v, inSize)
	}
	return resizeTap{idx: idx, w: w}
}

// resizeTap 表示某一输出坐标在一个轴向上的采样下标与权重。
type resizeTap struct {
	idx    []int
	w      []float64
	extrap bool
}

// resizeAxisTaps 计算单轴采样核。non-antialias 时与既有 4D 快速路径公式一致；
// antialias 时按 ONNX 参考实现的 stretched-triangle/cubic 核计算（仅下采样拉伸滤波）。
func resizeAxisTaps(outCoord, inSize, outSize int, scale float64, roiStart, roiEnd float64, mode, coordMode, nearestMode string, cubicA float64, antialias, excludeOutside bool) resizeTap {
	x, extrap := resizeInputCoordScaleROI(outCoord, inSize, outSize, scale, coordMode, roiStart, roiEnd)
	if extrap {
		return resizeTap{extrap: true}
	}
	switch mode {
	case "nearest":
		raw := resizeNearestIndexAtCoord(x, nearestMode)
		if excludeOutside && (raw < 0 || raw >= inSize) {
			return resizeTap{idx: []int{0}, w: []float64{0}}
		}
		return resizeTap{idx: []int{clampIndex(raw, inSize)}, w: []float64{1}}
	case "linear":
		if antialias {
			return resizeAntialiasTaps(x, inSize, outSize, scale, "linear", cubicA, excludeOutside)
		}
		x0 := int(math.Floor(x))
		f := x - float64(x0)
		return finalizeResizeTap([]int{x0, x0 + 1}, []float64{1 - f, f}, inSize, excludeOutside)
	case "cubic":
		if antialias {
			return resizeAntialiasTaps(x, inSize, outSize, scale, "cubic", cubicA, excludeOutside)
		}
		xInt := int(math.Floor(x))
		raw := make([]int, 4)
		w := make([]float64, 4)
		for j, k := range []int{-1, 0, 1, 2} {
			raw[j] = xInt + k
			w[j] = cubicWeight(x-float64(xInt+k), cubicA)
		}
		return finalizeResizeTap(raw, w, inSize, excludeOutside)
	}
	return resizeTap{idx: []int{0}, w: []float64{1}}
}

// resizeAntialiasTaps 计算 ONNX Resize antialias 权重：
// 把线/triangle 或 cubic 核按 max(1, 1/scale) 拉伸；下采样时更多输入像素参与。
func resizeAntialiasTaps(x float64, inSize, outSize int, axisScale float64, mode string, cubicA float64, excludeOutside bool) resizeTap {
	scale := axisScale
	if scale > 1 {
		scale = 1
	}
	if scale <= 0 {
		scale = 1
	}
	xi := math.Floor(x)
	ratio := 1.0
	if x != xi {
		ratio = x - xi
	}
	var coeffs []float64
	switch mode {
	case "linear":
		start := int(math.Floor(-1/scale)) + 1
		footprint := 2 - 2*start
		coeffs = make([]float64, 0, footprint)
		for i := start; i < start+footprint; i++ {
			arg := (float64(i) - ratio) * scale
			w := 1 - math.Abs(arg)
			if w < 0 {
				w = 0
			}
			coeffs = append(coeffs, w)
		}
	case "cubic":
		iStart := int(math.Floor(-2/scale)) + 1
		iEnd := 2 - iStart
		coeffs = make([]float64, 0, iEnd-iStart)
		for i := iStart; i < iEnd; i++ {
			arg := scale * (float64(i) - ratio)
			coeffs = append(coeffs, cubicWeight(arg, cubicA))
		}
	}
	sum := 0.0
	for _, c := range coeffs {
		sum += c
	}
	if sum == 0 {
		sum = 1
	}
	for i := range coeffs {
		coeffs[i] /= sum
	}

	// 与 ONNX 参考实现 _get_neighbor_idxes 的 padded-edge 排序规则一致。
	n := len(coeffs)
	pad := (n + 1) / 2
	xp := x + float64(pad)
	p := int(math.Floor(xp))
	frac := xp - float64(p)
	var offset int
	if n%2 == 0 {
		if frac == 0 {
			offset = -(n / 2)
		} else {
			offset = -(n / 2) + 1
		}
	} else {
		base := -((n - 1) / 2)
		if frac <= 0.5 {
			offset = base
		} else {
			offset = base + 1
		}
	}
	startPadded := p + offset
	raw := make([]int, n)
	for j := 0; j < n; j++ {
		raw[j] = startPadded + j - pad
	}
	return finalizeResizeTap(raw, coeffs, inSize, excludeOutside)
}

// resizeGeneric 按可分离方式对需要改变尺寸的轴依次插值（linear/cubic，含 antialias）。
// 未改变尺寸的轴直接保留；非 4D 以及 N/C 变化/antialias 场景均走此路径。
func resizeGeneric[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, mode, coordMode, nearestMode string, cubicA float64, antialias, excludeOutside bool, axisScales, roiStarts, roiEnds []float64, extrapolationValue float64) *tensor.Dense[T] {
	shape := t.Shape()
	ndim := shape.NDim()
	curShape := shape.Clone()
	src := t.Data()
	data := make([]float64, len(src))
	for i, v := range src {
		data[i] = float64(v)
	}

	for ax := 0; ax < ndim; ax++ {
		inSize := curShape[ax]
		outSize := outShape[ax]
		roiIdentity := coordMode != "tf_crop_and_resize" || (math.Abs(roiStarts[ax]) <= 1e-12 && math.Abs(roiEnds[ax]-1) <= 1e-12)
		if outSize == inSize && math.Abs(axisScales[ax]-1) <= 1e-12 && roiIdentity {
			// 仅当尺寸与坐标 scale 都为 1 且 ROI 为默认 [0,1] 时才严格恒等；
			// keep_aspect 舍入或 tf_crop ROI 裁剪时仍需插值。
			continue
		}
		inner := 1
		for d := ax + 1; d < ndim; d++ {
			inner *= curShape[d]
		}
		outer := 1
		for d := 0; d < ax; d++ {
			outer *= curShape[d]
		}
		taps := make([]resizeTap, outSize)
		for oc := 0; oc < outSize; oc++ {
			taps[oc] = resizeAxisTaps(oc, inSize, outSize, axisScales[ax], roiStarts[ax], roiEnds[ax], mode, coordMode, nearestMode, cubicA, antialias, excludeOutside)
		}
		newData := make([]float64, outer*outSize*inner)
		for o := 0; o < outer; o++ {
			baseIn := o * inSize * inner
			baseOut := o * outSize * inner
			for oc := 0; oc < outSize; oc++ {
				tap := taps[oc]
				outBase := baseOut + oc*inner
				if tap.extrap {
					// tf_crop_and_resize：越出 [0, inSize-1] 的输出坐标直接取 extrapolation_value。
					for k := 0; k < inner; k++ {
						newData[outBase+k] = extrapolationValue
					}
					continue
				}
				for k := 0; k < inner; k++ {
					sum := 0.0
					for j, si := range tap.idx {
						sum += tap.w[j] * data[baseIn+si*inner+k]
					}
					newData[outBase+k] = sum
				}
			}
		}
		data = newData
		curShape[ax] = outSize
	}

	out := make([]T, len(data))
	for i, v := range data {
		out[i] = T(v)
	}
	return tensor.NewDense[T](outShape.Clone(), out)
}

// resizeNearestNCHW は空間次元のみの nearest resize を
// 行・列インデックステーブルの事前計算+チャネル並列で処理する
// (汎用パスの毎要素座標分解を回避。写像は resizeNearestIndex と同一)。
func resizeNearestNCHW[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, coordMode, nearestMode string) *tensor.Dense[T] {
	inShape := t.Shape()
	N, C, inH, inW := inShape[0], inShape[1], inShape[2], inShape[3]
	outH, outW := outShape[2], outShape[3]
	src := t.Data()
	out := make([]T, outShape.Size())

	rowIdx := make([]int, outH)
	for oh := range rowIdx {
		rowIdx[oh] = clampIndex(resizeNearestIndex(oh, inH, outH, coordMode, nearestMode), inH)
	}
	colIdx := make([]int, outW)
	for ow := range colIdx {
		colIdx[ow] = clampIndex(resizeNearestIndex(ow, inW, outW, coordMode, nearestMode), inW)
	}

	workers := 1
	if N*C*outH*outW >= elementwiseParallelMin {
		workers = activeActConfig.ParallelOpsWorkers()
	}
	forEachIndexParallel(N*C, workers, func(nc int) {
		baseIn := nc * inH * inW
		baseOut := nc * outH * outW
		for oh := 0; oh < outH; oh++ {
			srcRow := src[baseIn+rowIdx[oh]*inW : baseIn+rowIdx[oh]*inW+inW]
			outRow := out[baseOut+oh*outW : baseOut+oh*outW+outW]
			for ow, ci := range colIdx {
				outRow[ow] = srcRow[ci]
			}
		}
	})
	return tensor.NewDense[T](outShape, out)
}

func resizeCubicNCHW[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, coordMode string, cubicCoeffA float64) *tensor.Dense[T] {
	inShape := t.Shape()
	N, C, inH, inW := inShape[0], inShape[1], inShape[2], inShape[3]
	outH, outW := outShape[2], outShape[3]
	src := t.Data()
	out := make([]T, outShape.Size())

	for n := 0; n < N; n++ {
		for c := 0; c < C; c++ {
			baseIn := (n*C + c) * inH * inW
			baseOut := (n*C + c) * outH * outW
			for oh := 0; oh < outH; oh++ {
				iy := resizeInputCoord(oh, inH, outH, coordMode)
				yInt := int(math.Floor(iy))
				for ow := 0; ow < outW; ow++ {
					ix := resizeInputCoord(ow, inW, outW, coordMode)
					xInt := int(math.Floor(ix))
					sum := 0.0
					for ky := -1; ky <= 2; ky++ {
						sy := clampIndex(yInt+ky, inH)
						wy := cubicWeight(iy-float64(yInt+ky), cubicCoeffA)
						rowBase := baseIn + sy*inW
						for kx := -1; kx <= 2; kx++ {
							sx := clampIndex(xInt+kx, inW)
							wx := cubicWeight(ix-float64(xInt+kx), cubicCoeffA)
							sum += float64(src[rowBase+sx]) * wy * wx
						}
					}
					out[baseOut+oh*outW+ow] = T(sum)
				}
			}
		}
	}
	return tensor.NewDense[T](outShape, out)
}

func cubicWeight(x, a float64) float64 {
	ax := math.Abs(x)
	if ax <= 1 {
		return (a+2)*ax*ax*ax - (a+3)*ax*ax + 1
	}
	if ax < 2 {
		return a*ax*ax*ax - 5*a*ax*ax + 8*a*ax - 4*a
	}
	return 0
}

func resizeNearestIndex(outCoord, inSize, outSize int, coordMode, nearestMode string) int {
	scale := 1.0
	if inSize > 0 {
		scale = float64(outSize) / float64(inSize)
	}
	return resizeNearestIndexScale(outCoord, inSize, outSize, scale, coordMode, nearestMode)
}

func resizeNearestIndexScale(outCoord, inSize, outSize int, scale float64, coordMode, nearestMode string) int {
	return resizeNearestIndexAtCoord(resizeInputCoordScale(outCoord, inSize, outSize, scale, coordMode), nearestMode)
}

func resizeNearestIndexAtCoord(coord float64, nearestMode string) int {
	switch nearestMode {
	case "floor":
		return int(math.Floor(coord))
	case "ceil":
		return int(math.Ceil(coord))
	case "round_prefer_ceil":
		// 恰好 .5 时取较大下标（向上）。
		return int(math.Floor(coord + 0.5))
	default:
		// ONNX 默认 round_prefer_floor：恰好 .5 时取较小下标（向下）。
		// 对非 .5 坐标与四舍五入一致。
		fl := math.Floor(coord)
		if coord-fl > 0.5 {
			return int(fl) + 1
		}
		return int(fl)
	}
}

// resizeInputCoordScaleROI 计算输入坐标并返回是否越界（仅 tf_crop_and_resize 会越界）。
// tf_crop_and_resize 的坐标公式与 roi 相关，且不使用 scale；越界由调用方输出 extrapolation_value。
func resizeInputCoordScaleROI(outCoord, inSize, outSize int, scale float64, coordMode string, roiStart, roiEnd float64) (float64, bool) {
	if outSize <= 0 {
		return 0, false
	}
	if coordMode == "tf_crop_and_resize" {
		var xOri float64
		if outSize == 1 {
			xOri = 0.5 * (roiStart + roiEnd) * float64(inSize-1)
		} else {
			xOri = float64(outCoord)*(roiEnd-roiStart)*float64(inSize-1)/float64(outSize-1) + roiStart*float64(inSize-1)
		}
		if xOri < 0 || xOri > float64(inSize-1) {
			return xOri, true
		}
		return xOri, false
	}
	return resizeInputCoordScale(outCoord, inSize, outSize, scale, coordMode), false
}

// resizeInputCoord 使用 out/in 作为 scale（标准 sizes stretch 与旧快速路径的语义）。
func resizeInputCoord(outCoord, inSize, outSize int, coordMode string) float64 {
	scale := 1.0
	if inSize > 0 {
		scale = float64(outSize) / float64(inSize)
	}
	return resizeInputCoordScale(outCoord, inSize, outSize, scale, coordMode)
}

// resizeInputCoordScale 按 ONNX Resize 的 coordinate_transformation_mode 把输出坐标
// 映射到输入坐标；scale 为坐标变换使用的重采样比例（通常 out/in；keep_aspect 与
// scales 输入时可能不同于 out/in）。
func resizeInputCoordScale(outCoord, inSize, outSize int, scale float64, coordMode string) float64 {
	if outSize <= 0 {
		return 0
	}
	if scale == 0 {
		scale = 1
	}
	switch coordMode {
	case "asymmetric":
		return float64(outCoord) / scale
	case "align_corners":
		if outSize == 1 {
			return 0
		}
		return float64(outCoord) * float64(inSize-1) / float64(outSize-1)
	case "half_pixel":
		return (float64(outCoord)+0.5)/scale - 0.5
	case "half_pixel_symmetric":
		// ONNX Resize-19: adjustment = outSize / (scale*inSize), center = inSize/2,
		// offset = center*(1-adjustment), x_ori = offset + (x+0.5)/scale - 0.5。
		if scale > 0 {
			if outputWidth := scale * float64(inSize); outputWidth > 0 {
				adjustment := float64(outSize) / outputWidth
				offset := 0.5 * float64(inSize) * (1 - adjustment)
				return offset + (float64(outCoord)+0.5)/scale - 0.5
			}
		}
		return (float64(outCoord)+0.5)/scale - 0.5
	case "pytorch_half_pixel":
		// ONNX Resize: output_length > 1 时与 half_pixel 相同，否则取 0。
		if outSize > 1 {
			return (float64(outCoord)+0.5)/scale - 0.5
		}
		return 0
	default:
		return float64(outCoord) / scale
	}
}

func resizeLinearNCHW[T tensor.Numeric](t *tensor.Dense[T], outShape tensor.Shape, coordMode string) *tensor.Dense[T] {
	inShape := t.Shape()
	N, C, inH, inW := inShape[0], inShape[1], inShape[2], inShape[3]
	outH, outW := outShape[2], outShape[3]
	src := t.Data()
	out := make([]T, outShape.Size())

	// 補間係数は行・列それぞれ独立なので事前計算する(ピクセルごとの再計算を排除)
	x0s := make([]int, outW)
	x1s := make([]int, outW)
	lxs := make([]float64, outW)
	for ow := 0; ow < outW; ow++ {
		ix := resizeInputCoord(ow, inW, outW, coordMode)
		x0 := int(math.Floor(ix))
		lxs[ow] = ix - float64(x0)
		x0s[ow] = clampIndex(x0, inW)
		x1s[ow] = clampIndex(x0+1, inW)
	}
	y0s := make([]int, outH)
	y1s := make([]int, outH)
	lys := make([]float64, outH)
	for oh := 0; oh < outH; oh++ {
		iy := resizeInputCoord(oh, inH, outH, coordMode)
		y0 := int(math.Floor(iy))
		lys[oh] = iy - float64(y0)
		y0s[oh] = clampIndex(y0, inH)
		y1s[oh] = clampIndex(y0+1, inH)
	}

	workers := 1
	if N*C*outH*outW >= elementwiseParallelMin {
		workers = activeActConfig.ParallelOpsWorkers()
	}
	forEachIndexParallel(N*C, workers, func(nc int) {
		baseIn := nc * inH * inW
		baseOut := nc * outH * outW
		for oh := 0; oh < outH; oh++ {
			ly := lys[oh]
			hy := 1.0 - ly
			row0 := baseIn + y0s[oh]*inW
			row1 := baseIn + y1s[oh]*inW
			outRow := baseOut + oh*outW
			for ow := 0; ow < outW; ow++ {
				lx := lxs[ow]
				hx := 1.0 - lx
				v00 := float64(src[row0+x0s[ow]])
				v01 := float64(src[row0+x1s[ow]])
				v10 := float64(src[row1+x0s[ow]])
				v11 := float64(src[row1+x1s[ow]])
				out[outRow+ow] = T(v00*hy*hx + v01*hy*lx + v10*ly*hx + v11*ly*lx)
			}
		}
	})
	return tensor.NewDense[T](outShape, out)
}

func clampIndex(v, size int) int {
	if v < 0 {
		return 0
	}
	if v >= size {
		return size - 1
	}
	return v
}

// GridSample (bilinear, 4D only)
func opGridSample(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	mode := node.GetAttrString("mode", "bilinear")
	paddingMode := node.GetAttrString("padding_mode", "zeros")
	alignCorners := node.GetAttrInt("align_corners", 0) != 0

	switch x := inputs[0].(type) {
	case *tensor.Dense[float32]:
		grid := inputs[1].(*tensor.Dense[float32])
		return []tensor.Tensor{gridSampleF32(x, grid, mode, paddingMode, alignCorners)}, nil
	default:
		return nil, fmt.Errorf("GridSample: unsupported type %T", inputs[0])
	}
}

// gridSamplePad applies the padding_mode coordinate transform (border clamp /
// reflection) to a denormalized coordinate. "zeros" is left untouched here —
// it is instead handled by bounds-checking at sample time so out-of-range
// reads become 0.
func gridSamplePad(v float64, size int, paddingMode string, alignCorners bool) float64 {
	switch paddingMode {
	case "border":
		return clampFloat64(v, 0, float64(size-1))
	case "reflection":
		return clampFloat64(gridSampleReflect(v, size, alignCorners), 0, float64(size-1))
	default: // "zeros"
		return v
	}
}

func clampFloat64(v, lo, hi float64) float64 {
	if hi < lo {
		return lo
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampInt(v, size int) int {
	if v < 0 {
		return 0
	}
	if v > size-1 {
		return size - 1
	}
	return v
}

// gridSampleReflect mirrors PyTorch/ONNX GridSample's reflection padding:
// reflects v back and forth over [twiceLow/2, twiceHigh/2] until it lands in range.
func gridSampleReflect(v float64, size int, alignCorners bool) float64 {
	if size == 1 {
		return 0
	}
	var twiceLow, twiceHigh float64
	if alignCorners {
		twiceLow, twiceHigh = 0, float64(2*(size-1))
	} else {
		twiceLow, twiceHigh = -1, float64(2*size-1)
	}
	lo := twiceLow / 2
	span := (twiceHigh - twiceLow) / 2
	v = math.Abs(v - lo)
	extra := math.Mod(v, span)
	flips := int(math.Floor(v / span))
	if flips%2 == 0 {
		return extra + lo
	}
	return span - extra + lo
}

func gridSampleF32(x, grid *tensor.Dense[float32], mode, paddingMode string, alignCorners bool) *tensor.Dense[float32] {
	xs := x.Shape()    // [N, C, Hin, Win]
	gs := grid.Shape() // [N, Hout, Wout, 2]
	N, C, Hin, Win := xs[0], xs[1], xs[2], xs[3]
	Hout, Wout := gs[1], gs[2]

	xData := x.Data()
	gData := grid.Data()
	out := make([]float32, N*C*Hout*Wout)

	for n := 0; n < N; n++ {
		for h := 0; h < Hout; h++ {
			for w := 0; w < Wout; w++ {
				gIdx := n*Hout*Wout*2 + h*Wout*2 + w*2
				gx := float64(gData[gIdx])
				gy := float64(gData[gIdx+1])

				// Denormalize grid coordinates
				var ix, iy float64
				if alignCorners {
					ix = (gx + 1) / 2 * float64(Win-1)
					iy = (gy + 1) / 2 * float64(Hin-1)
				} else {
					ix = ((gx+1)*float64(Win) - 1) / 2
					iy = ((gy+1)*float64(Hin) - 1) / 2
				}
				ix = gridSamplePad(ix, Win, paddingMode, alignCorners)
				iy = gridSamplePad(iy, Hin, paddingMode, alignCorners)

				for c := 0; c < C; c++ {
					var val float32
					if mode == "nearest" {
						rx := int(math.Round(ix))
						ry := int(math.Round(iy))
						if rx >= 0 && rx < Win && ry >= 0 && ry < Hin {
							val = xData[n*C*Hin*Win+c*Hin*Win+ry*Win+rx]
						}
					} else { // bilinear
						x0 := int(math.Floor(ix))
						y0 := int(math.Floor(iy))
						x1 := x0 + 1
						y1 := y0 + 1
						wa := float32((float64(x1) - ix) * (float64(y1) - iy))
						wb := float32((ix - float64(x0)) * (float64(y1) - iy))
						wc := float32((float64(x1) - ix) * (iy - float64(y0)))
						wd := float32((ix - float64(x0)) * (iy - float64(y0)))
						base := n*C*Hin*Win + c*Hin*Win
						getSafe := func(y, x int) float32 {
							if paddingMode != "zeros" {
								// Coordinates were already clamped/reflected into range above;
								// the floor+1 corner can still step one pixel past the border.
								return xData[base+clampInt(y, Hin)*Win+clampInt(x, Win)]
							}
							if y >= 0 && y < Hin && x >= 0 && x < Win {
								return xData[base+y*Win+x]
							}
							return 0
						}
						val = wa*getSafe(y0, x0) + wb*getSafe(y0, x1) + wc*getSafe(y1, x0) + wd*getSafe(y1, x1)
					}
					out[n*C*Hout*Wout+c*Hout*Wout+h*Wout+w] = val
				}
			}
		}
	}
	return tensor.NewDense[float32](tensor.Shape{N, C, Hout, Wout}, out)
}

// Upsample (opset <= 9, equivalent to Resize with scales)
func opUpsample(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	mode := node.GetAttrString("mode", "nearest")

	// scales from input[1] (opset 9) or attribute (opset 7)
	var scales []float32
	if len(inputs) > 1 && inputs[1] != nil {
		switch sc := inputs[1].(type) {
		case *tensor.Dense[float32]:
			scales = sc.Data()
		case *tensor.Dense[float64]:
			for _, v := range sc.Data() {
				scales = append(scales, float32(v))
			}
		}
	}
	if len(scales) == 0 {
		attrScales := node.GetAttrFloats("scales", nil)
		scales = attrScales
	}

	switch dt := inputs[0].(type) {
	case *tensor.Dense[float32]:
		// Upsample-9 的坐标语义与 Resize-10 相同：asymmetric，nearest 为 floor。
		return []tensor.Tensor{resizeDense(dt, scales, nil, mode, "asymmetric", "floor", -0.75)}, nil
	default:
		return nil, fmt.Errorf("Upsample: unsupported type %T", inputs[0])
	}
}
