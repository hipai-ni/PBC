// ============================================================================
// File: l1_compute.c
// Description:
//     l1_compute golden: for i in [0, in_len),
//         Y[i] = swap16(A[addr_start + i])
//         swap16(x) = ((x & 0xffff) << 16) | ((x >> 16) & 0xffff)
//     Matches app/l1/2_compute/l1_compute.v ref_prmt_swap16 / write_ref_out.
// Revision:
//     r0p0: initial C golden and selftest. 2026/10/20
// ToDo:
//     C results alone do not establish UPU execution or timing.
// ============================================================================

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p1: 恢复独立 CPU 自测入口，保留合并后的参考函数。Codex，2026/11/05。

#include <stdint.h>

typedef uint32_t dtype;

dtype l1_compute_swap16(dtype x)
{
	return ((x & 0xffffu) << 16) | ((x >> 16) & 0xffffu);
}

#include <riscv_vector.h>
int l1_compute(const dtype *A, dtype *Y, int in_len, int addr_start)
{
	int i;

	if (in_len <= 0)
		return 0;
	A += addr_start;
	i = 0;
	while (i < in_len) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(in_len - i));
		vuint32m4_t v = __riscv_vle32_v_u32m4(A + i, vl);
		vuint32m4_t lo = __riscv_vand_vx_u32m4(v, 0xffffu, vl);
		vuint32m4_t hi = __riscv_vsrl_vx_u32m4(v, 16, vl);
		lo = __riscv_vsll_vx_u32m4(lo, 16, vl);
		__riscv_vse32_v_u32m4(Y + i, __riscv_vor_vv_u32m4(lo, hi, vl), vl);
		i += (int)vl;
	}
	return in_len;
}


#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	dtype input[32], output[16], sentinel = 7;
	int errors = 0;
	for (int i = 0; i < 32; ++i)
		input[i] = 0x12345678u + (uint32_t)i;
	uint64_t start = perf_monitor_start();
	int count = l1_compute(input, output, 16, 16);
	uint64_t end = perf_monitor_end();
	errors += count != 16;
	for (int i = 0; i < 16; ++i) {
		uint32_t expected = 0x56881234u + ((uint32_t)i << 16);
		if (output[i] != expected) {
			printf("FAIL: compute[%d] %08x expected %08x\n",
			       i, (unsigned)output[i], (unsigned)expected);
			++errors;
		}
	}
	errors += l1_compute_swap16(0xa5a55a5au) != 0x5a5aa5a5u;
	errors += l1_compute(input, &sentinel, 0, 16) != 0;
	errors += l1_compute(input, &sentinel, -1, 16) != 0 || sentinel != 7;
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_compute selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
