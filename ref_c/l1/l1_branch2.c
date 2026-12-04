/*
 * l1_branch2.c：按 l1_branch2.v 的 C 语义编码零游程。
 * 连续零输出 (cnt,0)，每个非零输入输出 (1,value)，结束时补齐尾部零游程。
 * input、output 不重叠；output 至少容纳 2*in_len 个 32 位字。
 * in_len<=0 不写入；正长度须满足 2*in_len<=INT_MAX，返回实际输出字数。
 * Revision: r0p0，提取最小独立 C 参照。Codex，2026/10/10。
 */

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p1: 恢复独立 CPU 自测入口，使用新参数顺序和输出字数。Codex，2026/11/05。

#include <stdint.h>

typedef uint32_t dtype;

int l1_branch2(const dtype *input, dtype *output, int in_len)
{
	int i, out_len = 0;
	dtype cnt = 0;

	for (i = 0; i < in_len; i++) {
		dtype value = input[i];
		if (value == 0) {
			cnt++;
		} else {
			if (cnt != 0) {
				output[out_len++] = cnt;
				output[out_len++] = 0;
				cnt = 0;
			}
			output[out_len++] = 1;
			output[out_len++] = value;
		}
	}
	if (cnt != 0) {
		output[out_len++] = cnt;
		output[out_len++] = 0;
	}
	return out_len;
}

#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	const dtype input[16] = {0, 0, 7, 0, 9, 9, 0, 0, 0, 1, 2, 0, 3, 4, 0, 0};
	const dtype expected[24] = {2, 0, 1, 7, 1, 0, 1, 9, 1, 9, 3, 0,
				    1, 1, 1, 2, 1, 0, 1, 3, 1, 4, 2, 0};
	dtype output[33], zeros[16] = {0}, sentinel = 7;
	int errors = 0;
	for (int i = 0; i < 33; ++i)
		output[i] = 0xdeadbeefu;
	uint64_t start = perf_monitor_start();
	int count = l1_branch2(input, output, 16);
	uint64_t end = perf_monitor_end();
	errors += count != 24;
	for (int i = 0; i < 24; ++i) {
		if (output[i] != expected[i]) {
			printf("FAIL: branch2[%d] %08x expected %08x\n",
			       i, (unsigned)output[i], (unsigned)expected[i]);
			++errors;
		}
	}
	for (int i = 24; i < 33; ++i)
		errors += output[i] != 0xdeadbeefu;
	errors += l1_branch2(zeros, output, 16) != 2 || output[0] != 16 || output[1] != 0;
	errors += l1_branch2(input, &sentinel, 0) != 0;
	errors += l1_branch2(input, &sentinel, -1) != 0 || sentinel != 7;
	printf("branch2: in_len=16 out_len=%d\n", count);
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_branch2 selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
