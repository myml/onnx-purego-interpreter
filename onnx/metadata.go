package onnx

// Metadata 返回模型顶层 metadata_props 的键值副本。
//
// ONNX 模型可以把运行参数（如 TTS 的 sample_rate、speaker_id、add_blank，
// ASR 的 LFR/CMVN 参数）存放在 ModelProto.metadata_props 中。返回副本，
// 调用方修改它不会影响 Session。
func (s *Session) Metadata() map[string]string {
	out := make(map[string]string, len(s.metadata))
	for k, v := range s.metadata {
		out[k] = v
	}
	return out
}
