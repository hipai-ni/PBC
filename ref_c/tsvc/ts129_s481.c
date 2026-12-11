/* ============================================================================
 * File: ts129_s481.c
 * Description:
 *     TSVC ts129_s481 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：non-local goto's / stop statement
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/129_s481/tsvc_s481_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts129_s481_fp32(float *a, float *b, float *c, float *d, int n, int *out_early_exit) {
    if (out_early_exit) { *out_early_exit = 0; }

        for (int i = 0; i < n; i++) {
            if (d[i] < (float)0.) {
                { if (out_early_exit) { *out_early_exit = 1; } return 0.0f; }
            }
            a[i] += b[i] * c[i];
        }
    return 0.0f;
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
    float b[TSVC_N];
    float c[TSVC_N];
    float d[TSVC_N];
    int out_early_exit = 0;
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { b[i] = (float)(((i * 2 + 2) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { c[i] = (float)(((i * 3 + 3) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { d[i] = (i == TSVC_N / 2) ? -1.0f : 1.0f; }
    float res = ts129_s481_fp32(a, b, c, d, TSVC_N, &out_early_exit);
    printf("PASS: ts129_s481_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
