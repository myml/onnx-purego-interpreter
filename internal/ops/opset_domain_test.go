package ops

import (
	"sort"
	"testing"
)

// TestContribOpDomainRegistrations 验证 com.microsoft 贡献域算子同时以带域键和
// 历史空域别名注册，且 ai.onnx.ml 的注册保持不变。
func TestContribOpDomainRegistrations(t *testing.T) {
	r := NewRegistry()
	RegisterAll(r)
	for _, key := range []string{
		"com.microsoft::Attention",
		"com.microsoft::RotaryEmbedding",
		"Attention",       // 历史空域别名（兼容旧导出器/直接查表）
		"RotaryEmbedding", // 历史空域别名
		"ai.onnx.ml::TreeEnsembleRegressor",
		"ai.onnx.ml::TreeEnsembleClassifier",
		"ai.onnx.ml::ZipMap",
		"Add",
	} {
		if r.Lookup(key) == nil {
			t.Errorf("registry missing key %q", key)
		}
	}
}

// TestRegisteredOpDomains 验证 analysis 依赖的 domain 分组与注册表一致。
func TestRegisteredOpDomains(t *testing.T) {
	domains := RegisteredOpDomains()

	checkDomain := func(domain string, wantOps ...string) {
		got := append([]string(nil), domains[domain]...)
		sort.Strings(got)
		for _, want := range wantOps {
			idx := sort.SearchStrings(got, want)
			if idx >= len(got) || got[idx] != want {
				t.Errorf("domain %q: missing op %q (have %v)", domain, want, got)
			}
		}
	}
	checkDomain("com.microsoft", "Attention", "RotaryEmbedding")
	checkDomain("ai.onnx.ml", "TreeEnsembleRegressor", "TreeEnsembleClassifier", "ZipMap")
	checkDomain("", "Add", "RandomNormalLike", "MatMulInteger", "Attention")

	// 带域 key 不应被拆进默认域以外的错误分组：确保 "::" 只按首个 "::" 切分。
	for domain, names := range domains {
		for _, name := range names {
			if name == "" || name[0] == ':' {
				t.Errorf("domain %q has malformed op name %q", domain, name)
			}
		}
	}
}
