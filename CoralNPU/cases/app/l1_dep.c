// l1_dep 独立 C 参考：依据同目录 .v 的 x/y/tmp 递推合同。
// init0/init1 为业务初态；必须先输出 x+y，再依次执行 x=y、y=tmp。
// Revision: r0p0: 补齐独立 C kernel。Agent+ym, 2026/10/13
// Revision: r0p1: 恢复独立 CPU 自测入口，按void接口检查完整递推与回绕。Codex，2026/11/05。
#include <stdint.h>

void l1_dep(uint32_t *output, int len, uint32_t init0, uint32_t init1)
{
    uint32_t x = init0;
    uint32_t y = init1;
    for (int i = 0; i < len; ++i) {
        uint32_t tmp = x + y;
        output[i] = tmp;
        x = y;
        y = tmp;
    }
}

#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	const uint32_t expected[32] = {
		2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584,
		4181, 6765, 10946, 17711, 28657, 46368, 75025, 121393,
		196418, 317811, 514229, 832040, 1346269, 2178309, 3524578, 5702887
	};
	const uint32_t expected_wrap[4] = {0, 1, 1, 2};
	uint32_t output[32], wrap[4], sentinel = 7;
	int errors = 0;
	uint64_t start = perf_monitor_start();
	l1_dep(output, 32, 1, 1);
	uint64_t end = perf_monitor_end();
	for (int i = 0; i < 32; ++i) {
		if (output[i] != expected[i]) {
			printf("FAIL: dep[%d] %08x expected %08x\n",
			       i, (unsigned)output[i], (unsigned)expected[i]);
			++errors;
		}
	}
	l1_dep(wrap, 4, 0xffffffffu, 1);
	for (int i = 0; i < 4; ++i)
		errors += wrap[i] != expected_wrap[i];
	l1_dep(&sentinel, 0, 1, 1);
	l1_dep(&sentinel, -1, 1, 1);
	errors += sentinel != 7;
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_dep selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
