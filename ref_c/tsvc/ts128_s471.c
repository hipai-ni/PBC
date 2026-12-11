/* ============================================================================
 * File: ts128_s471.c
 * Description:
 *     TSVC ts128_s471 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：call statements
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/128_s471/tsvc_s471_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

static int s471s(void) {
    return 0;
}

float ts128_s471_fp32(float *b, float *c, float *d, float *e, float *x, int n) {

        for (int i = 0; i < n; i++) {
            x[i] = b[i] + d[i] * d[i];
            s471s();
            b[i] = c[i] + d[i] * e[i];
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
    float b[TSVC_N];
    float c[TSVC_N];
    float d[TSVC_N];
    float e[TSVC_N];
    float x[TSVC_N];
    for (int i = 0; i < TSVC_N; ++i) { b[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { c[i] = (float)(((i * 2 + 2) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { d[i] = (float)(((i * 3 + 3) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { e[i] = (float)(((i * 4 + 4) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { x[i] = (float)(((i * 5 + 5) % 17) - 8) * 0.25f + 0.125f; }
    float res = ts128_s471_fp32(b, c, d, e, x, TSVC_N);
    printf("PASS: ts128_s471_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
