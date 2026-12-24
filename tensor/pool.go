package tensor

import (
	"sync"
	"unsafe"
)

// 这里实现的是运行期 float32 中间缓冲区的复用池，而不是模型权重/用户输入的所有者。
// 只有通过 NewDenseFloat32Pooled 创建、且在 lowering 最后使用点被确认没有别名的
// 张量才会在运行期归还缓冲区；图输出、输入、初始化权重、子图捕获和 view 永不归还。
//
// 使用按容量分级的 sync.Pool：按 2 的幂分桶，Get 时取不小于请求长度的缓冲区，
// 避免每个尺寸建一个池，也避免把超大临时张量长期留在池中。
const (
	maxPooledFloat32 = 8 << 20 // 32 MiB，单个缓冲区上限
	f32PoolClasses   = 24      // 2^0 .. 2^23 elements
)

var float32Pools [f32PoolClasses]sync.Pool

func f32PoolClass(n int) int {
	c := 0
	for c < f32PoolClasses-1 && (1<<c) < n {
		c++
	}
	return c
}

// GetFloat32 从池中取一个长度为 n 且已清零的 float32 缓冲区。
func GetFloat32(n int) []float32 {
	if n <= 0 {
		return make([]float32, 0)
	}
	b := GetFloat32Uninitialized(n)
	clear(b)
	return b
}

// GetFloat32Uninitialized 从池中取一个长度为 n 的 float32 缓冲区，内容未定义。
// 调用方必须完整写入所有元素；若可能依赖零初始化，应改用 GetFloat32。
func GetFloat32Uninitialized(n int) []float32 {
	if n <= 0 {
		return make([]float32, 0)
	}
	if n <= maxPooledFloat32 {
		c := f32PoolClass(n)
		if v := float32Pools[c].Get(); v != nil {
			if b, ok := v.([]float32); ok && cap(b) >= n {
				return b[:n]
			}
		}
	}
	return make([]float32, n)
}

// PutFloat32 把 float32 缓冲区归还到池中；容量超过池上限的直接丢弃交给 GC。
func PutFloat32(b []float32) {
	if cap(b) == 0 || cap(b) > maxPooledFloat32 {
		return
	}
	c := f32PoolClass(cap(b))
	float32Pools[c].Put(b[:0])
}

// SharesBuffer 报告两个张量是否引用同一段 float32 底层内存（含带偏移的视图）。
// 只用于池化所有权判断：任何重叠都不能回收任一侧的缓冲区。
func SharesBuffer(a, b Tensor) bool {
	da, ok := a.(*Dense[float32])
	if !ok {
		return false
	}
	db, ok := b.(*Dense[float32])
	if !ok {
		return false
	}
	aa, bb := da.Data(), db.Data()
	if len(aa) == 0 || len(bb) == 0 {
		return false
	}
	a0 := uintptr(unsafe.Pointer(&aa[0]))
	a1 := a0 + uintptr(len(aa))*unsafe.Sizeof(aa[0])
	b0 := uintptr(unsafe.Pointer(&bb[0]))
	b1 := b0 + uintptr(len(bb))*unsafe.Sizeof(bb[0])
	return a0 < b1 && b0 < a1
}
