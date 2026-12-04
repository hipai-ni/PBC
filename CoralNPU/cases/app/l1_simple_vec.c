// ============================================================================
// File: l1_simple.c
// Description:
//     l1_simple golden: for i in [0, in_len), Y[i] = A[i] + s
//     32-bit wrap matches UPU add and l1_simple.v write_ref_out.
//     UPT0 Heavy (MB0->MB1) and UPT1 Medm (MB2->MB3) share this function.
//     in_len <= 0 writes nothing.
// Revision:
//     r0p0: initial C golden and selftest. 2026/09/27
//     r0p1: DATA_DISTRIBUTION selects linear or random inputs. 2026/09/28
//     r0p2: DUT timed with perf_monitor_start/end. 2026/10/07
// ToDo:
//     C results alone do not establish UPU execution or timing.
// ============================================================================

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p3: 恢复独立 CPU 自测入口，保留合并后的参考函数。Codex，2026/11/05。

#include <stdint.h>

typedef int32_t dtype;

#include <riscv_vector.h>
int l1_simple(const dtype *A, dtype *Y, int in_len, dtype s)
{
	int i;

	if (in_len <= 0)
		return 0;
	i = 0;
	while (i < in_len) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(in_len - i));
		vint32m4_t v = __riscv_vle32_v_i32m4(A + i, vl);
		__riscv_vse32_v_i32m4(Y + i, __riscv_vadd_vx_i32m4(v, s, vl), vl);
		i += (int)vl;
	}
	return in_len;
}


#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	dtype input[16], out0[16], out1[16];
	dtype wrap_input = INT32_MAX, wrap_output = 0, sentinel = 7;
	uint64_t cycle0, cycle1, cycle2, cycle3;
	int errors = 0;
	for (int i = 0; i < 16; ++i)
		input[i] = (dtype)(0x01230000u + (uint32_t)i);
	cycle0 = perf_monitor_start();
	int n0 = l1_simple(input, out0, 16, 0x12340000);
	cycle1 = perf_monitor_end();
	cycle2 = perf_monitor_start();
	int n1 = l1_simple(input, out1, 16, 0x12340000);
	cycle3 = perf_monitor_end();
	errors += n0 != 16 || n1 != 16;
	for (int i = 0; i < 16; ++i) {
		uint32_t expected = 0x13570000u + (uint32_t)i;
		if ((uint32_t)out0[i] != expected || (uint32_t)out1[i] != expected) {
			printf("FAIL: simple[%d] %08x/%08x expected %08x\n",
			       i, (unsigned)out0[i], (unsigned)out1[i], (unsigned)expected);
			++errors;
		}
	}
	errors += l1_simple(&wrap_input, &wrap_output, 1, 1) != 1;
	errors += (uint32_t)wrap_output != 0x80000000u;
	errors += l1_simple(input, &sentinel, 0, 1) != 0;
	errors += l1_simple(input, &sentinel, -1, 1) != 0 || sentinel != 7;
	printf("cycle out0: %llu\n", (unsigned long long)(cycle1 - cycle0));
	printf("cycle out1: %llu\n", (unsigned long long)(cycle3 - cycle2));
	printf("%s: l1_simple selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
