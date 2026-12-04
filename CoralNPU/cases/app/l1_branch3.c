// ============================================================================
// File: l1_branch3.c
// Description:
//     complex while with sentinel values (skip x==5, break x==4, else x+10)
//     参数为输入、输出和长度，返回压紧输出数；设备默认长度32。
// Revision:
//     r0p0: initial version. cp, 2026/08/02
//     r0p1: complete setup/test/run framework. Agent, 2026/08/02
//     r0p2: 提取参数化业务函数，输入输出驱动移入检查器。Codex, 2026/10/22
// ToDo:
// ============================================================================

// UPU 检查器定义 L1_REFERENCE_ONLY，仅编译业务函数；直接编译则运行 CPU 自测。
// Revision: r0p3: 恢复独立 CPU 自测入口，按参数化接口检查压紧与返回值。Codex，2026/11/05。

#include <stdint.h>

/* 普通输入须使 x+10 落在 int32_t 的已定义域；输入输出不重叠。 */
int l1_branch3(const int32_t *input, int32_t *output, int len)
{
    int i = 0;
    int j = 0;

    while (i < len) {
        int32_t x = input[i];
        if (x == 5) {
            i++;
        } else if (x == 4) {
            break;
        } else {
            output[j] = x + 10;
            j++;
            i++;
        }
    }
    return j;
}

#ifndef L1_REFERENCE_ONLY
#include <stdio.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t input[32], output[32];
    const int32_t expected[15] = {20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};
    const int32_t skip_stop[4] = {5, 5, 4, 1};
    const int32_t mixed[5] = {5, -10, 3, 5, 0};
    int errors = 0;
    for (int i = 0; i < 32; ++i) {
        input[i] = i == 3 ? 5 : (i == 16 ? 4 : i + 10);
        output[i] = -7;
    }
    uint64_t start = perf_monitor_start();
    int count = l1_branch3(input, output, 32);
    uint64_t end = perf_monitor_end();
    errors += count != 15;
    for (int i = 0; i < 15; ++i) {
        if (output[i] != expected[i]) {
            printf("FAIL: branch3[%d] %d expected %d\n", i, (int)output[i], (int)expected[i]);
            ++errors;
        }
    }
    for (int i = 15; i < 32; ++i)
        errors += output[i] != -7;
    output[0] = -7;
    errors += l1_branch3(skip_stop, output, 4) != 0 || output[0] != -7;
    errors += l1_branch3(mixed, output, 5) != 3;
    errors += output[0] != 0 || output[1] != 13 || output[2] != 10;
    output[0] = -7;
    errors += l1_branch3(input, output, 0) != 0;
    errors += l1_branch3(input, output, -1) != 0 || output[0] != -7;
    printf("branch3: in_len=32 out_len=%d\n", count);
    printf("cycle dut: %llu\n", (unsigned long long)(end - start));
    printf("%s: l1_branch3 selftest\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
#endif
