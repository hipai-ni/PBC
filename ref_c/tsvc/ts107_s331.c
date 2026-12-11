/* ============================================================================
 * File: ts107_s331.c
 * Description:
 *     TSVC ts107_s331 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：search loops / if to last-1
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/107_s331/tsvc_s331_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts107_s331_fp32(float *a, int n, int *out_index) {
    int j;
    float chksum;

        j = -1;
        for (int i = 0; i < n; i++) {
            if (a[i] < (float)0.) {
                j = i;
            }
        }
        chksum = (float) j;
    if (out_index) { *out_index = j; }
    return (float)(chksum);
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
    int out_index = -1;
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    float res = ts107_s331_fp32(a, TSVC_N, &out_index);
    printf("PASS: ts107_s331_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
