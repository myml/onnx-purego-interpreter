#!/usr/bin/env bash
# 基准门禁：在当前 CPU 上比较 5x16 K=11 汇编内核与 Go 回退内核的 ns/op。
# 只做相对比较（同一进程/同一输入），避免不同机器绝对 ms 不可比。
# 无 AVX2/FMA 或非 Linux 环境直接跳过（由测试环境决定，不让无 AVX2 的 runner 失败）。
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Linux" ]] || ! grep -qE '(^| )avx2( |$)' /proc/cpuinfo 2>/dev/null || ! grep -qE '(^| )fma( |$)' /proc/cpuinfo 2>/dev/null; then
  echo "bench-gate: skip (requires Linux + AVX2 + FMA)"
  exit 0
fi

export GOEXPERIMENT=simd
out="$(go test ./internal/ops -run '^$' -bench 'BenchmarkConv1dTap5x16(Asm|Go)K11$' -benchmem -benchtime=200ms -count=5)"
printf '%s\n' "$out"

median() {
  awk -v name="$1" '$1 ~ ("^" name) {print $3}' <<<"$out" | sort -n | awk '{v[NR]=$1} END {if (NR==0) {print "0"; exit}; print (NR%2 ? v[(NR+1)/2] : (v[NR/2]+v[NR/2+1])/2)}'
}
asm="$(median BenchmarkConv1dTap5x16AsmK11)"
go="$(median BenchmarkConv1dTap5x16GoK11)"
if [[ -z "$asm" || -z "$go" || "$asm" == "0" || "$go" == "0" ]]; then
  echo "bench-gate: FAIL (missing benchmark result)" >&2
  exit 1
fi
echo "bench-gate: asm median=${asm}ns/op, go median=${go}ns/op"
awk -v a="$asm" -v g="$go" 'BEGIN { if (a > g * 1.05) { printf "bench-gate: FAIL (asm is %.2fx of go, limit 1.05x)\n", a/g; exit 1 } printf "bench-gate: PASS (asm is %.3fx of go)\n", a/g }'
