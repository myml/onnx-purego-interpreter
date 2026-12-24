package ir

import "github.com/Kazuhito00/onnx-purego-interpreter/internal/frontend"

// UnknownOpset 表示节点/图缺少可用的 opset 版本信息。
// 注意区分：结构体零值 0 在手工构造的 IR 中常见，而 FromFrontend 对缺失
// opset 导入的节点会显式写入 UnknownOpset；所有 opset 相关逻辑应把
// <= 0 视为"未知"，不要猜成某个具体版本（例如 18）。
const UnknownOpset int64 = -1

// CanonicalDomain 把 ONNX domain 归一化为运行时使用的规范 domain。
// 默认域别名 "ai.onnx" 统一为空串；其它域（ai.onnx.ml、com.microsoft 等）不变。
// frontend 与 lowering 共用同一规则，避免解码、校验、查表三处不一致。
func CanonicalDomain(domain string) string {
	return frontend.CanonicalDomain(domain)
}

// CanonicalOpsets 返回归一化 domain 后的 opset 导入列表副本；保留重复项交由校验层判定。
func CanonicalOpsets(opsets []OpsetImport) []OpsetImport {
	if len(opsets) == 0 {
		return nil
	}
	out := make([]OpsetImport, len(opsets))
	for i, oi := range opsets {
		out[i] = OpsetImport{Domain: CanonicalDomain(oi.Domain), Version: oi.Version}
	}
	return out
}
