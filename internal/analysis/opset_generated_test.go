package analysis_test

import (
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/analysis"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/frontend"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/reader"
)

// TestGeneratedTestdataSatisfiesDefaultOpsetPolicy 用真实的解码→IR→校验链路
// 扫一遍 CI 生成的 testdata（testdata/ops、testdata/ml），确保默认严格策略不会
// 误伤合法测试模型；同时固定"frontend 归一化 + IR 继承 opset + analysis 校验"三者协同。
// testdata 缺失时 Skip（由 CI 先运行 testdata/generate_test_models.py 生成）。
func TestGeneratedTestdataSatisfiesDefaultOpsetPolicy(t *testing.T) {
	root := filepath.Join("..", "..", "testdata")
	var modelPaths []string
	for _, sub := range []string{"ops", "ml"} {
		dir := filepath.Join(root, sub)
		if _, err := os.Stat(dir); err != nil {
			continue
		}
		err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && d.Name() == "model.onnx" {
				modelPaths = append(modelPaths, path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", dir, err)
		}
	}
	if len(modelPaths) == 0 {
		t.Skip("testdata not generated; run testdata/generate_test_models.py first")
	}

	for _, modelPath := range modelPaths {
		modelPath := modelPath
		rel, _ := filepath.Rel(root, modelPath)
		t.Run(rel, func(t *testing.T) {
			data, err := os.ReadFile(modelPath)
			if err != nil {
				t.Fatalf("read model: %v", err)
			}
			pb, err := reader.DecodeBytes(data)
			if err != nil {
				t.Fatalf("decode model: %v", err)
			}
			fm, err := frontend.Build(pb)
			if err != nil {
				t.Fatalf("frontend.Build: %v", err)
			}
			g, err := ir.FromFrontend(fm)
			if err != nil {
				t.Fatalf("ir.FromFrontend: %v", err)
			}
			report := analysis.ValidateModelOpsets(g, analysis.DefaultOpsetPolicy())
			if len(report.Errors) != 0 {
				t.Fatalf("default opset policy rejected generated model %s:\n%v", rel, report.ErrorStrings())
			}
			if len(report.Warnings) != 0 {
				t.Logf("warnings for %s: %v", rel, report.WarningStrings())
			}
		})
	}
}
