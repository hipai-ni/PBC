/* ============================================================================
 * File: ts116_s421.c
 * Description:
 *     TSVC ts116_s421 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：storage classes and equivalencing / equivalence- no overlap
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/116_s421/tsvc_s421_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts116_s421_fp32(float *a, float *flat_2d_array, int n, int m) {
    (void)m;
    float *yy = NULL;
    float *xx = NULL;
    xx = flat_2d_array;

        yy = xx;
        for (int i = 0; i < n - 1; i++) {
            xx[i] = yy[i+1] + a[i];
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
    float flat_2d_array[(TSVC_M * TSVC_M + TSVC_N + 64)];
    for (int i = 0; i < TSVC_N; ++i) { a[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M + TSVC_N + 64); ++i) { flat_2d_array[i] = (float)(((i * 2 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts116_s421_fp32(a, flat_2d_array, TSVC_N, TSVC_M);
    printf("PASS: ts116_s421_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
