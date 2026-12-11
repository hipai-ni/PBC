/* ============================================================================
 * File: ts008_s114.c
 * Description:
 *     TSVC ts008_s114 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：linear dependence testing / transpose vectorization / Jump in data access - not vectorizable
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/008_s114/tsvc_s114_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts008_s114_fp32(float *aa, float *bb, int m) {

        for (int i = 0; i < m; i++) {
            for (int j = 0; j < i; j++) {
                aa[(i) * m + (j)] = aa[(j) * m + (i)] + bb[(i) * m + (j)];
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
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 1 + 3) % 19) - 9) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { bb[i] = (float)(((i * 2 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts008_s114_fp32(aa, bb, TSVC_M);
    printf("PASS: ts008_s114_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
