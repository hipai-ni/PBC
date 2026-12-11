/* ============================================================================
 * File: ts111_s343.c
 * Description:
 *     TSVC ts111_s343 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：packing / pack 2-d array into one dimension / not vectorizable, value of k in unknown at each iteration
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/111_s343/tsvc_s343_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts111_s343_fp32(float *aa, float *bb, float *flat_2d_array, int m) {
    int k;

        k = -1;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                if (bb[(j) * m + (i)] > (float)0.) {
                    k++;
                    flat_2d_array[k] = aa[(j) * m + (i)];
                }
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
    float aa[(TSVC_M * TSVC_M)];
    float bb[(TSVC_M * TSVC_M)];
    float flat_2d_array[(TSVC_M * TSVC_M + TSVC_N + 64)];
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 1 + 3) % 19) - 9) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { bb[i] = (float)(((i * 2 + 3) % 19) - 9) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M + TSVC_N + 64); ++i) { flat_2d_array[i] = (float)(((i * 3 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts111_s343_fp32(aa, bb, flat_2d_array, TSVC_M);
    printf("PASS: ts111_s343_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
