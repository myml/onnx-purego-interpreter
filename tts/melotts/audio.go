package melotts

import "math"

// scaleSilence 对应 sherpa-onnx GeneratedAudio::ScaleSilence：
// 把长度至少 0.2 秒、幅度 <=0.01 的连续静音区间按 scale 压缩/拉伸。
// 该函数的细节（阈值、边界是否含等号、末尾静音判断）按 C++ 实现逐行对齐，
// 以便和 N150 当前服务的音频样本数一致。
//
// scale 超出 [0.01, 10] 或为 NaN 时与 sherpa 一样直接返回原样本（不缩放）。
// 注意返回的切片可能复用输入底层数组。
func scaleSilence(samples []float32, sampleRate int, scale float64) []float32 {
	// sherpa 的 ScaleSilence 参数是 float；这里先收窄到 float32，使边界判断与
	// n = int32(len * scale) 的浮点舍入都与 C++ 完全一致（例如 scale=0.667、
	// 静音段 49997 样本时，float32 乘积为 33348，而 float64 会截成 33347）。
	s := float32(scale)
	if s == 1 {
		return samples
	}
	if !(s >= 0.01 && s <= 10.0) {
		return samples
	}
	threshold := int(float64(sampleRate) * 0.2)
	if threshold <= 0 {
		return samples
	}
	type interval struct{ start, end int }
	var intervals []interval
	last := -1
	n := len(samples)
	i := 0
	for ; i < n; i++ {
		if math.Abs(float64(samples[i])) <= 0.01 {
			if last == -1 {
				last = i
			}
			continue
		}
		if last != -1 && i-last < threshold {
			last = -1
			continue
		}
		if last != -1 {
			intervals = append(intervals, interval{last, i})
			last = -1
		}
	}
	// 与 C++ 一致：末尾静音用严格大于；中间静音用 >= threshold 判定。
	if last != -1 && n-last > threshold {
		intervals = append(intervals, interval{last, n})
	}
	if len(intervals) == 0 {
		return samples
	}
	out := make([]float32, 0, len(samples))
	i = 0
	for _, in := range intervals {
		out = append(out, samples[i:in.start]...)
		i = in.end
		length := in.end - in.start
		newLen := int(float32(length) * s)
		if newLen <= length {
			out = append(out, samples[in.start:in.start+newLen]...)
			continue
		}
		out = append(out, samples[in.start:in.end]...)
		out = append(out, make([]float32, newLen-length)...)
	}
	if i < n {
		out = append(out, samples[i:]...)
	}
	return out
}
