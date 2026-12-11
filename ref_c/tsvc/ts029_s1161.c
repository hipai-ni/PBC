/* ============================================================================
 * File: ts029_s1161.c
 * Description:
 *     TSVC ts029_s1161 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：control flow / tests for recognition of loop independent dependences / between statements in mutually exclusive regions.
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/029_s1161/tsvc_s1161_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts029_s1161_fp32(float *a, float *b, float *c, float *d, float *e, int n) {

        for (int i = 0; i < n-1; ++i) {
            if (c[i] < (float)0.) {
                goto L20;
            }
            a[i] = c[i] + d[i] * e[i];
            goto L10;
L20:
            b[i] = a[i] + d[i] * d[i];
L10:
            ;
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
    float e[TSVC_N];
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { b[i] = (float)(((i * 2 + 2) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { c[i] = (float)(((i * 3 + 3) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { d[i] = (float)(((i * 4 + 4) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { e[i] = (float)(((i * 5 + 5) % 17) - 8) * 0.25f + 0.125f; }
    float res = ts029_s1161_fp32(a, b, c, d, e, TSVC_N);
    printf("PASS: ts029_s1161_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
