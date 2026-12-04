/*
 * l1_mlayer.c：按 l1_mlayer.v 开头的 C 语义计算 C=A*B。
 * A[m*k]、B[k*n]、C[m*n] 连续行主序，C 不与 A、B 重叠。
 * 32 位无符号乘法、累加均回绕；尺寸乘积须能由 size_t 表示且数组足够大。
 * 返回输出元素数；m 或 n 为 0 不写入，k 为 0 时输出零矩阵。
 * Revision: r0p1，对齐检查器输入接口，保留原函数及默认样例。Codex，2026/10/21。
 * Revision: r0p0，提取最小独立 C 参照。Codex，2026/10/10。
 */

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p2: 恢复独立 CPU 自测入口，默认8×16×16并检查零K与回绕。Codex，2026/11/05。

#include <stddef.h>
#include <stdint.h>

typedef uint32_t dtype;

#include <riscv_vector.h>
size_t l1_mlayer(const dtype *A, const dtype *B, dtype *C,
		 size_t m, size_t k, size_t n)
{
	size_t i, j, r;

	if (m == 0 || n == 0)
		return 0;
	for (i = 0; i < m; i++) {
		j = 0;
		while (j < n) {
			size_t vl = __riscv_vsetvl_e32m4(n - j);
			vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0, vl);
			for (r = 0; r < k; r++) {
				vuint32m4_t b = __riscv_vle32_v_u32m4(B + r * n + j, vl);
				acc = __riscv_vmacc_vx_u32m4(acc, A[i * k + r], b, vl);
			}
			__riscv_vse32_v_u32m4(C + i * n + j, acc, vl);
			j += vl;
		}
	}
	return m * n;
}


#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	enum { M = 8, K = 16, N = 16 };
	static dtype a[M * K], b[K * N], c[M * N];
	const dtype edge_a[4] = {0xffffffffu, 2, 0x80000000u, 3};
	const dtype edge_b[4] = {2, 0xffffffffu, 0x80000000u, 4};
	const dtype expected_edge[4] = {0xfffffffeu, 9, 0x80000000u, 0x8000000cu};
	dtype edge_c[4];
	int errors = 0;
	for (int i = 0; i < M; ++i)
		for (int r = 0; r < K; ++r)
			a[i * K + r] = (dtype)(i + 1 + r);
	for (int r = 0; r < K; ++r)
		for (int j = 0; j < N; ++j)
			b[r * N + j] = (dtype)(r + 1 + j);
	uint64_t start = perf_monitor_start();
	size_t count = l1_mlayer(a, b, c, M, K, N);
	uint64_t end = perf_monitor_end();
	errors += count != M * N;
	/* sum(r)=120、sum(r*r)=1240，直接核对本组输入的闭式结果。 */
	for (int i = 0; i < M; ++i) {
		for (int j = 0; j < N; ++j) {
			dtype expected = (dtype)(16 * (i + 1) * (j + 1) + 120 * (i + j + 2) + 1240);
			if (c[i * N + j] != expected) {
				printf("FAIL: mlayer[%d,%d] %08x expected %08x\n",
				       i, j, (unsigned)c[i * N + j], (unsigned)expected);
				++errors;
			}
		}
	}
	errors += l1_mlayer(edge_a, edge_b, edge_c, 2, 2, 2) != 4;
	for (int i = 0; i < 4; ++i)
		errors += edge_c[i] != expected_edge[i];
	errors += l1_mlayer(edge_a, edge_b, edge_c, 2, 0, 2) != 4;
	for (int i = 0; i < 4; ++i)
		errors += edge_c[i] != 0;
	edge_c[0] = 7;
	errors += l1_mlayer(edge_a, edge_b, edge_c, 0, 2, 2) != 0 || edge_c[0] != 7;
	errors += l1_mlayer(edge_a, edge_b, edge_c, 2, 2, 0) != 0 || edge_c[0] != 7;
	printf("mlayer: M=8 K=16 N=16 out_len=%d\n", (int)count);
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_mlayer selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
