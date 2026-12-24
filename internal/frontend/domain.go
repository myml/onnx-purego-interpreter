package frontend

// DefaultDomain 是 ONNX 默认域（ai.onnx）的规范表示。
// ONNX 中默认域既可能写成空串 ""，也可能被导出器写成 "ai.onnx"，
// 运行时统一归一化为空串，以便注册表与 lowering 只维护一份默认域键。
const DefaultDomain = ""

// CanonicalDomain 把 ONNX domain 归一化为运行时使用的规范 domain。
// 只有默认域的别名 "ai.onnx" 会被改写；"ai.onnx.ml"、"com.microsoft" 等
// 自定义域保持原样（注意 "ai.onnx.ml" 与 "ai.onnx" 是两个不同的域）。
func CanonicalDomain(domain string) string {
	if domain == "ai.onnx" {
		return DefaultDomain
	}
	return domain
}

// CanonicalOpsets 返回归一化 domain 后的 opset 导入列表副本。
// 该函数保留重复项（例如同时导入 "" 与 "ai.onnx" 归一化后都会变成 ""），
// 由 analysis 层统一判定重复/冲突，避免在解码阶段静默丢弃信息。
func CanonicalOpsets(opsets []OpsetImport) []OpsetImport {
	if len(opsets) == 0 {
		return nil
	}
	out := make([]OpsetImport, len(opsets))
	for i, oi := range opsets {
		out[i] = OpsetImport{
			Domain:  CanonicalDomain(oi.Domain),
			Version: oi.Version,
		}
	}
	return out
}
