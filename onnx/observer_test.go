package onnx

import "testing"

type noAllocTestObserver struct {
	ProgressLogger
}

func (noAllocTestObserver) WantsAllocStats() bool { return false }

// TestObserverAllocStatsGating 验证默认关闭的 Profiler 不会触发逐节点 MemStats 读取，
// 启用 Profiler、ProgressLogger 或未知观察者时保持原有统计行为，并支持显式 opt-out。
func TestObserverAllocStatsGating(t *testing.T) {
	disabled := NewProfiler()
	list := observerList{disabled}
	if list.hasActiveObservers() {
		t.Fatal("disabled profiler should not be active")
	}
	if list.wantsAllocStats() {
		t.Fatal("disabled profiler should not request alloc stats")
	}

	enabled := NewProfiler()
	enabled.Enable()
	list = observerList{enabled}
	if !list.wantsAllocStats() {
		t.Fatal("enabled profiler should request alloc stats")
	}

	list = observerList{&ProgressLogger{}}
	if !list.wantsAllocStats() {
		t.Fatal("progress logger should keep alloc stats by default")
	}

	list = observerList{&noAllocTestObserver{}}
	if list.wantsAllocStats() {
		t.Fatal("observer opting out should skip alloc stats")
	}

	list = observerList{disabled, &ProgressLogger{}}
	if !list.hasActiveObservers() || !list.wantsAllocStats() {
		t.Fatal("active progress logger should enable observation")
	}
}
