/* ============================================================================
 * File: ts096_s317.c
 * Description:
 *     TSVC ts096_s317 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：reductions / product reductio vectorize with / 1. scalar expansion of factor, and product reduction
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/096_s317/tsvc_s317_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts096_s317_fp32(int n) {
    float q;

        q = (float)1.;
        for (int i = 0; i < n/2; i++) {
            q *= (float).99;
        }
    return (float)(q);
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


    float res = ts096_s317_fp32(TSVC_N);
    printf("PASS: ts096_s317_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
