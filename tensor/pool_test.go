package tensor

import "testing"

// TestFloat32BufferPoolZeroed 验证池返回的零初始化缓冲区确实被清零，且归还后
// 再次获取不会拿到长度不足的切片；只验证语义，不依赖 sync.Pool 一定复用。
func TestFloat32BufferPoolZeroed(t *testing.T) {
	b := GetFloat32Uninitialized(128)
	for i := range b {
		b[i] = 7
	}
	PutFloat32(b)
	c := GetFloat32(128)
	if len(c) != 128 {
		t.Fatalf("len=%d", len(c))
	}
	for i, v := range c {
		if v != 0 {
			t.Fatalf("c[%d]=%v, want 0", i, v)
		}
	}
	PutFloat32(c)
}

// TestDensePoolOwnership 验证池化所有权与 MarkNonPoolable/ReleaseBuffer 的边界：
// 标记为共享后 ReleaseBuffer 不得归还或清空数据。
func TestDensePoolOwnership(t *testing.T) {
	b := GetFloat32Uninitialized(16)
	d := NewDenseFloat32Pooled(Shape{16}, b)
	if d.Data() == nil || len(d.Data()) != 16 {
		t.Fatalf("unexpected data")
	}
	MarkNonPoolable(d)
	d.ReleaseBuffer()
	if d.Data() == nil {
		t.Fatalf("shared tensor must keep data after ReleaseBuffer")
	}
	PutFloat32(d.Data())

	e := NewDenseFloat32Pooled(Shape{16}, GetFloat32Uninitialized(16))
	ReleaseBuffer(e)
	if e.Data() != nil {
		t.Fatalf("released pooled tensor should drop data reference")
	}
}
