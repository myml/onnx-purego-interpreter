// 本文件实现 SenseVoice 的纯 Go 声音前端：
// 16 kHz 单声道 PCM -> Kaldi 风格 80 维 fbank -> LFR(7,6) -> metadata CMVN。
//
// 实现目标是与 sherpa-onnx 2.0.4 内部使用的 kaldi-native-fbank（KNF）在默认
// SenseVoice 参数下保持数值兼容：
//
//   - 帧长 25 ms（400 样本），帧移 10 ms（160 样本），snip_edges=true
//   - 去直流偏移（remove_dc_offset=true）
//   - 预加重系数 0.97
//   - Hamming 窗：0.54 - 0.46*cos(2*pi*i/(N-1))
//   - 512 点 FFT（round_to_power_of_two=true），功率谱 |X|^2
//   - 80 个 Kaldi 风格三角 mel 滤波器（20 Hz ~ 8000 Hz，mel = 1127*ln(1+f/700)）
//   - 对数 fbank：log(max(energy, FLT_EPSILON))
//   - LFR：窗口 7 帧、步长 6，T_lfr = ceil(T/6)，边界 clamp 到首/末帧
//   - CMVN：(x + neg_mean) * inv_stddev（来自 ONNX metadata，各 560 维）
//
// 不依赖 CGO、外部库或 SentencePiece。音频采样率固定 16 kHz；重采样由调用方完成。
package sensevoice

import (
	"math"
)

const (
	// SampleRate 是本包接受并处理的音频采样率（Hz）。输入必须是 16 kHz 单声道 PCM。
	SampleRate = 16000

	// fbank 帧参数与 SenseVoice 训练配置（config.yaml / export-onnx.py）一致。
	fbankFrameLengthSamples = 400 // 25 ms @ 16 kHz
	fbankFrameShiftSamples  = 160 // 10 ms @ 16 kHz
	fbankFFTSize            = 512 // round_to_power_of_two(400)
	fbankNumMelBins         = 80
	fbankLowFreq            = 20.0
	fbankHighFreq           = 8000.0 // metadata 中 high_freq=0 即 Nyquist
	fbankPreemphCoeff       = 0.97
	// fbankLogEps 是 KNF 默认的 use_log_floor=true 时使用的 FLT_EPSILON。
	// 注意：KNF 默认做 log(max(energy, eps)) 硬下限；不要改成 log(energy + eps)。
	fbankLogEps = float32(1.1920928955078125e-07)

	// minAudioSamples 是最短可识别音频（25 ms）。snip_edges=true 时少于 400 个样本
	// 会得到 0 个 fbank 帧，模型无法处理。
	minAudioSamples = fbankFrameLengthSamples
)

// melBank 描述一个三角 mel 滤波器：从功率谱第 offset 个 bin 开始，权重为 weights。
type melBank struct {
	offset  int
	weights []float32
}

// fbankFrontend 持有 KNF 兼容 fbank 所需的常量窗函数与 mel 滤波器组。
type fbankFrontend struct {
	window [fbankFrameLengthSamples]float32
	banks  []melBank
}

// defaultFrontend 是只读的全局前端实例（SenseVoice 参数固定，构造后无状态）。
var defaultFrontend = newFbankFrontend()

// newFbankFrontend 构造与 KNF 一致的窗函数和 mel 滤波器组。
func newFbankFrontend() *fbankFrontend {
	f := &fbankFrontend{}
	// Hamming 窗：KNF 的 a = 2*pi/(frame_length-1)，在 double 中计算后存为 float。
	// KNF: window[i] = 0.54 - 0.46 * cos(a*i)。
	const a = 2.0 * math.Pi / float64(fbankFrameLengthSamples-1)
	for i := 0; i < fbankFrameLengthSamples; i++ {
		f.window[i] = float32(0.54 - 0.46*math.Cos(a*float64(i)))
	}
	f.banks = buildMelBanks()
	return f
}

// melScale 是 Kaldi/HTK mel 刻度：mel = 1127 * ln(1 + f/700)。
// 与 KNF 一样在 float32 上运算，以尽量贴近参考特征。
func melScale(freq float32) float32 {
	return 1127.0 * float32(math.Log(float64(float32(1.0)+freq/700.0)))
}

// buildMelBanks 复刻 KNF InitKaldiMelBanks（is_librosa=false）。
//
// 关键细节（与 KNF 对齐）：
//   - FFT bin 中心频率为 i * sample_rate / padded_window_size，i 取 0..N/2-1（不含 Nyquist bin）
//   - 三角滤波器在 mel 域按 (left, center, right) 线性插值，条件为 left < mel < right
//   - num_bins=80 时个别低频 bin 可能没有 FFT bin 落入，此时按全零滤波器处理（KNF 行为）
func buildMelBanks() []melBank {
	const numFFTBins = fbankFFTSize / 2 // 256；KNF 不使用 Nyquist bin (256)
	fftBinWidth := float32(SampleRate) / float32(fbankFFTSize)

	nyquist := float32(0.5) * float32(SampleRate)
	highFreq := float32(fbankHighFreq)
	if highFreq <= 0 {
		highFreq = nyquist + highFreq // 与 KNF 一致：<=0 表示相对 Nyquist 的偏移
	}
	melLow := melScale(float32(fbankLowFreq))
	melHigh := melScale(highFreq)
	delta := (melHigh - melLow) / float32(fbankNumMelBins+1)

	banks := make([]melBank, fbankNumMelBins)
	for bin := 0; bin < fbankNumMelBins; bin++ {
		left := melLow + float32(bin)*delta
		center := melLow + float32(bin+1)*delta
		right := melLow + float32(bin+2)*delta

		first, last := -1, -1
		weights := make([]float32, numFFTBins)
		for i := 0; i < numFFTBins; i++ {
			mel := melScale(fftBinWidth * float32(i))
			if mel > left && mel < right {
				var w float32
				if mel <= center {
					w = (mel - left) / (center - left)
				} else {
					w = (right - mel) / (right - center)
				}
				weights[i] = w
				if first == -1 {
					first = i
				}
				last = i
			}
		}
		if first == -1 {
			banks[bin] = melBank{offset: 0, weights: nil}
			continue
		}
		banks[bin] = melBank{offset: first, weights: weights[first : last+1]}
	}
	return banks
}

// fftRadix2 就地计算长度为 2 的幂的复数 DFT（Cooley-Tukey，负号指数）。
// SenseVoice 仅需要 512 点；该实现无外部依赖，使用 float64 计算以减小舍入误差。
func fftRadix2(re, im []float64) {
	n := len(re)
	// 位反转置换。
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	// 蝶形运算。
	for length := 2; length <= n; length <<= 1 {
		ang := -2.0 * math.Pi / float64(length)
		wLenRe, wLenIm := math.Cos(ang), math.Sin(ang)
		half := length / 2
		for start := 0; start < n; start += length {
			wRe, wIm := 1.0, 0.0
			for k := 0; k < half; k++ {
				i0, i1 := start+k, start+k+half
				uRe, uIm := re[i0], im[i0]
				vRe := re[i1]*wRe - im[i1]*wIm
				vIm := re[i1]*wIm + im[i1]*wRe
				re[i0] = uRe + vRe
				im[i0] = uIm + vIm
				re[i1] = uRe - vRe
				im[i1] = uIm - vIm
				wRe, wIm = wRe*wLenRe-wIm*wLenIm, wRe*wLenIm+wIm*wLenRe
			}
		}
	}
}

// computeFbank 对已经是 16-bit 量纲（即 [-32768, 32767]）的波形计算 80 维 log-mel fbank。
// 返回扁平数组，长度为 numFrames*80；不足 25 ms 时返回 nil。
func (f *fbankFrontend) computeFbank(wave []float32) []float32 {
	n := len(wave)
	if n < fbankFrameLengthSamples {
		return nil
	}
	numFrames := 1 + (n-fbankFrameLengthSamples)/fbankFrameShiftSamples
	out := make([]float32, numFrames*fbankNumMelBins)

	var frame [fbankFFTSize]float32
	re := make([]float64, fbankFFTSize)
	im := make([]float64, fbankFFTSize)
	power := make([]float32, fbankFFTSize/2)

	for fi := 0; fi < numFrames; fi++ {
		start := fi * fbankFrameShiftSamples
		copy(frame[:fbankFrameLengthSamples], wave[start:start+fbankFrameLengthSamples])
		for i := fbankFrameLengthSamples; i < fbankFFTSize; i++ {
			frame[i] = 0
		}

		// 1) 去直流：在原始帧内求均值并减去（KNF RemoveDcOffset，float32 累加）。
		var sum float32
		for i := 0; i < fbankFrameLengthSamples; i++ {
			sum += frame[i]
		}
		mean := sum / float32(fbankFrameLengthSamples)
		for i := 0; i < fbankFrameLengthSamples; i++ {
			frame[i] -= mean
		}

		// 2) 预加重：KNF 从后向前，且 d[0] -= coeff*d[0]。
		for i := fbankFrameLengthSamples - 1; i > 0; i-- {
			frame[i] -= fbankPreemphCoeff * frame[i-1]
		}
		frame[0] -= fbankPreemphCoeff * frame[0]

		// 3) 加窗（零填充已在前面完成）。
		for i := 0; i < fbankFrameLengthSamples; i++ {
			frame[i] *= f.window[i]
		}

		// 4) 512 点实数 FFT，取功率谱。
		for i := 0; i < fbankFFTSize; i++ {
			re[i] = float64(frame[i])
			im[i] = 0
		}
		fftRadix2(re, im)
		for k := 0; k < fbankFFTSize/2; k++ {
			power[k] = float32(re[k]*re[k] + im[k]*im[k])
		}

		// 5) mel 滤波 + 对数。
		row := out[fi*fbankNumMelBins : (fi+1)*fbankNumMelBins]
		for b := range f.banks {
			bank := &f.banks[b]
			var energy float32
			for k, w := range bank.weights {
				energy += w * power[bank.offset+k]
			}
			if energy < fbankLogEps {
				energy = fbankLogEps
			}
			row[b] = float32(math.Log(float64(energy)))
		}
	}
	return out
}

// applyLFR 将 (frames, dim) 的 fbank 特征按 LFR 窗口 (windowSize, windowShift) 拼接。
//
// 行为与 sherpa-onnx 的 ApplyLfr 以及 FunASR 的 apply_lfr 一致：
//
//	outFrames = ceil(frames/windowShift)
//	对第 i 帧，取原始帧 [i*windowShift-left .. i*windowShift-left+windowSize-1]，
//	越界索引 clamp 到 [0, frames-1]，其中 left = (windowSize-1)/2。
//
// 返回拼接后的特征与输出帧数。
func applyLFR(in []float32, frames, dim, windowSize, windowShift int) ([]float32, int) {
	if frames <= 0 || dim <= 0 || windowSize <= 0 || windowShift <= 0 {
		return nil, 0
	}
	outFrames := (frames + windowShift - 1) / windowShift
	left := (windowSize - 1) / 2
	out := make([]float32, outFrames*windowSize*dim)
	for i := 0; i < outFrames; i++ {
		center := i * windowShift
		dst := out[i*windowSize*dim : (i+1)*windowSize*dim]
		for j := 0; j < windowSize; j++ {
			idx := center - left + j
			if idx < 0 {
				idx = 0
			} else if idx >= frames {
				idx = frames - 1
			}
			copy(dst[j*dim:(j+1)*dim], in[idx*dim:(idx+1)*dim])
		}
	}
	return out, outFrames
}

// applyCMVN 就地应用倒谱均值方差归一化：(x + negMean) * invStd。
// 所有运算保持 float32，与 FunASR/sherpa 的 float32 特征一致。
func applyCMVN(feat []float32, dim int, negMean, invStd []float32) {
	for off := 0; off+dim <= len(feat); off += dim {
		row := feat[off : off+dim]
		for j := 0; j < dim; j++ {
			row[j] = (row[j] + negMean[j]) * invStd[j]
		}
	}
}
