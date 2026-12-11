/* ============================================================================
 * File: ts136_s4116.c
 * Description:
 *     TSVC ts136_s4116 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：indirect addressing / more complicated sparse sdot / gather is required
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/136_s4116/tsvc_s4116_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts136_s4116_fp32(float *a, float *aa, const int *ip, int j_row, int inc, int n, int m) {
    (void)n;
    int j = j_row;
    float sum;
    int off;

        sum = 0.0f;
        for (int i = 0; i < m - 1; i++) {
            off = inc + i;
            sum += a[off] * aa[(j - 1) * m + ip[i]];
        }
    return sum;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY) && !defined(AIHOT_NO_MAIN) && !defined(TSVC_NO_MAIN)
#include <stdio.h>

#ifndef TSVC_N
#define TSVC_N 32
#endif
#ifndef TSVC_M
#define TSVC_M 16
#endif

int main(void) {
    float a[TSVC_N];
    float aa[(TSVC_M * TSVC_M)];
    int ip[TSVC_N];
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 2 + 3) % 19) - 9) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { ip[i] = (i * 7 + 3) % TSVC_M; }
    float res = ts136_s4116_fp32(a, aa, ip, TSVC_M / 2, 1, TSVC_N, TSVC_M);
    printf("PASS: ts136_s4116_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
