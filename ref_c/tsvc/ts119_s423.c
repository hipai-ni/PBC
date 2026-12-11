/* ============================================================================
 * File: ts119_s423.c
 * Description:
 *     TSVC ts119_s423 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：storage classes and equivalencing / common and equivalenced variables - with anti-dependence / do this again here
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=80、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/119_s423/tsvc_s423_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts119_s423_fp32(float *a, float *flat_2d_array, int n, int m) {
    (void)m;
    float *xx = NULL;
    int vl = 64;
    xx = flat_2d_array + vl;

        for (int i = 0; i < n - 1; i++) {
            flat_2d_array[i+1] = xx[i] + a[i];
        }
    return 0.0f;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY) && !defined(AIHOT_NO_MAIN) && !defined(TSVC_NO_MAIN)
#include <stdio.h>

#ifndef TSVC_N
#define TSVC_N 80
#endif
#ifndef TSVC_M
#define TSVC_M 16
#endif

int main(void) {
    float a[TSVC_N];
    float flat_2d_array[(TSVC_M * TSVC_M + TSVC_N + 64)];
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M + TSVC_N + 64); ++i) { flat_2d_array[i] = (float)(((i * 2 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts119_s423_fp32(a, flat_2d_array, TSVC_N, TSVC_M);
    printf("PASS: ts119_s423_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
