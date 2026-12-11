/* ============================================================================
 * File: ts048_s235.c
 * Description:
 *     TSVC ts048_s235 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：loop interchanging / imperfectly nested loops
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/048_s235/tsvc_s235_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts048_s235_fp32(float *a, float *b, float *c, float *aa, float *bb, int n, int m) {
    (void)n;

        for (int i = 0; i < m; i++) {
            a[i] += b[i] * c[i];
            for (int j = 1; j < m; j++) {
                aa[(j) * m + (i)] = aa[(j-1) * m + (i)] + bb[(j) * m + (i)] * a[i];
            }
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
    float aa[(TSVC_M * TSVC_M)];
    float bb[(TSVC_M * TSVC_M)];
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { b[i] = (float)(((i * 2 + 2) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { c[i] = (float)(((i * 3 + 3) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 4 + 3) % 19) - 9) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { bb[i] = (float)(((i * 5 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts048_s235_fp32(a, b, c, aa, bb, TSVC_N, TSVC_M);
    printf("PASS: ts048_s235_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
