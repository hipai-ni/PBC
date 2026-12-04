/*
 * l1_indirect.c：按 l1_indirect.v 开头的 C 语义执行带范围检查的直方图更新。
 * input 为有符号索引；仅在 0<=idx<in_len 时对 output[idx] 加 1。
 * output 保留调用者给定的初值，加法按 32 位无符号回绕；各数组不重叠。
 * input、output 至少有 in_len 项；write_values 可为 NULL，否则至少有 in_len 项。
 * 返回有效更新次数；write_values 按更新顺序保存新桶值，与 .v 的参考写流一致。
 * in_len<=0 不写入。
 * Revision: r0p0，提取最小独立 C 参照及其写流。Codex，2026/10/10。
 */

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p1: 恢复独立 CPU 自测入口，检查有效更新数、写流和桶终值。Codex，2026/11/05。

#include <stddef.h>
#include <stdint.h>

typedef uint32_t dtype;

int l1_indirect(const int32_t *input, dtype *output, int in_len,
		dtype *write_values)
{
	int i, write_count = 0;

	for (i = 0; i < in_len; i++) {
		int32_t idx = input[i];
		if (idx >= 0 && idx < in_len) {
			output[idx] += 1u;
			if (write_values != NULL)
				write_values[write_count] = output[idx];
			write_count++;
		}
	}
	return write_count;
}

#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
	const int32_t input[32] = {0, 0, 1, -1, 31, 31, 32, 2, 2, 2, 1, 0, 4, 4, 4, 4,
				   31, 3, 3, 3, 0, 1, -2, 33, 2, 31, 31, 0, 4, 3, 2, 1};
	const dtype expected_stream[28] = {11, 12, 12, 0xffffffffu, 0, 13, 14, 15,
		13, 13, 15, 16, 17, 18, 1, 14, 15, 16, 14, 14, 16, 2, 3, 15, 19, 17, 17, 15};
	const dtype first_bins[5] = {15, 15, 17, 17, 19};
	dtype bins[32], stream[32], sentinel = 7;
	int errors = 0;
	for (int i = 0; i < 32; ++i) {
		bins[i] = i == 31 ? 0xfffffffeu : 10u + (uint32_t)i;
		stream[i] = 0xdeadbeefu;
	}
	uint64_t start = perf_monitor_start();
	int count = l1_indirect(input, bins, 32, stream);
	uint64_t end = perf_monitor_end();
	errors += count != 28;
	for (int i = 0; i < 28; ++i) {
		if (stream[i] != expected_stream[i]) {
			printf("FAIL: indirect stream[%d] %08x expected %08x\n",
			       i, (unsigned)stream[i], (unsigned)expected_stream[i]);
			++errors;
		}
	}
	for (int i = 28; i < 32; ++i)
		errors += stream[i] != 0xdeadbeefu;
	for (int i = 0; i < 32; ++i) {
		dtype expected = i < 5 ? first_bins[i] : (i == 31 ? 3 : 10u + (uint32_t)i);
		if (bins[i] != expected) {
			printf("FAIL: indirect bin[%d] %08x expected %08x\n",
			       i, (unsigned)bins[i], (unsigned)expected);
			++errors;
		}
		bins[i] = i == 31 ? 0xfffffffeu : 10u + (uint32_t)i;
	}
	errors += l1_indirect(input, bins, 32, NULL) != 28;
	for (int i = 0; i < 32; ++i) {
		dtype expected = i < 5 ? first_bins[i] : (i == 31 ? 3 : 10u + (uint32_t)i);
		errors += bins[i] != expected;
	}
	errors += l1_indirect(input, &sentinel, 0, NULL) != 0;
	errors += l1_indirect(input, &sentinel, -1, NULL) != 0 || sentinel != 7;
	printf("indirect: in_len=32 updates=%d\n", count);
	printf("cycle dut: %llu\n", (unsigned long long)(end - start));
	printf("%s: l1_indirect selftest\n", errors ? "FAIL" : "PASS");
	return errors ? 1 : 0;
}
#endif
