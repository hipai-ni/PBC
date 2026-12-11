/* ============================================================================
 * File: ts024_s132.c
 * Description:
 *     TSVC ts024_s132 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：global data flow analysis / loop with multiple dimension ambiguous subscripts
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/024_s132/tsvc_s132_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts024_s132_fp32(float *b, float *c, float *aa, int n, int m) {
    (void)n;
    int m_row = 0;
    int j = m_row;
    int k = m_row + 1;

    for (int i = 1; i < m; i++) {
        aa[j * m + i] = aa[k * m + (i - 1)] + b[i] * c[1];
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
    float aa[(TSVC_M * TSVC_M)];
    for (int i = 0; i < TSVC_N; ++i) { b[i] = (float)(((i * 1 + 1) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < TSVC_N; ++i) { c[i] = (float)(((i * 2 + 2) % 17) - 8) * 0.25f + 0.125f; }
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 3 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts024_s132_fp32(b, c, aa, TSVC_N, TSVC_M);
    printf("PASS: ts024_s132_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
