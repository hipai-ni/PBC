// l1_branch1 独立 C 参考：依据同目录 .v 的左移合同。
// shift 的合法范围为 0..31；左移保留低 32 位，再作无符号饱和比较。
// Revision: r0p0: 补齐独立 C kernel。Agent+ym, 2026/10/13
// Revision: r0p1: 按用户要求把乘法改为左移，第三个参数为移位量。Codex, 2026/10/13
// Revision: r0p2: 恢复独立 CPU 自测入口，按左移接口检查回绕和饱和。Codex，2026/11/05。
#include <stdint.h>

void l1_branch1(uint32_t *a, int len, uint32_t shift, uint32_t t, uint32_t sat)
{
    for (int i = 0; i < len; ++i) {
        uint32_t v = a[i] << shift;
        if (v > t)
            v = sat;
        a[i] = v;
    }
}

#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	uint32_t values[32];
	uint32_t edge[] = {0x80000000u, 0x40000000u, 0xffffffffu, 0, 256, 257};
	const uint32_t expected_edge[] = {0, 0x5555ffffu, 0x5555ffffu, 0, 512, 0x5555ffffu};
	int errors = 0;
	for (int i = 0; i < 32; ++i)
		values[i] = 250u + (uint32_t)i;
	uint64_t start = perf_monitor_start();
	l1_branch1(values, 32, 1, 512, 0x5555ffffu);
	uint64_t end = perf_monitor_end();
	for (int i = 0; i < 32; ++i) {
		uint32_t expected = i <= 6 ? 500u + 2u * (uint32_t)i : 0x5555ffffu;
		if (values[i] != expected) {
			printf("FAIL: branch1[%d] %08x expected %08x\n",
			       i, (unsigned)values[i], (unsigned)expected);
			++errors;
		}
	}
	l1_branch1(edge, 6, 1, 512, 0x5555ffffu);
	for (int i = 0; i < 6; ++i)
		errors += edge[i] != expected_edge[i];
	uint32_t sentinel = 7;
	l1_branch1(&sentinel, 0, 1, 0, 0);
	l1_branch1(&sentinel, -1, 1, 0, 0);
	errors += sentinel != 7;
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_branch1 selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
