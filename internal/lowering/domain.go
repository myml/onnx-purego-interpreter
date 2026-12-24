package lowering

import "github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"

// opKeyFor 返回节点在注册表中的查找键。
// domain 按 ir.CanonicalDomain 归一化（"ai.onnx" 与 "" 同为默认域），
// 与 analysis 的校验、frontend 的解码保持同一规则。
func opKeyFor(node *ir.Node) string {
	domain := ir.CanonicalDomain(node.Domain)
	if domain == "" {
		return node.OpType
	}
	return domain + "::" + node.OpType
}
