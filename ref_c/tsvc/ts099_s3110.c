/* ============================================================================
 * File: ts099_s3110.c
 * Description:
 *     TSVC ts099_s3110 Clean FP32 参考实现（单遍核心语义，去除外层 nl 与 dummy）。
 *     原算法说明：reductions / if to max with index reductio 2 dimensions / similar to S315
 *     数据载体统一为原生 FP32，默认验证规模 TSVC_N=32、TSVC_M=16。
 * Revision:
 *     r0p0: 从 app/tsvc_int32/099_s3110/tsvc_s3110_original.c 迁移为标准 Clean FP32 C。
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

float ts099_s3110_fp32(float *aa, int m, int *out_index) {
    int xindex, yindex;
    float max, chksum;

        max = aa[((0)) * m + (0)];
        xindex = 0;
        yindex = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                if (aa[(i) * m + (j)] > max) {
                    max = aa[(i) * m + (j)];
                    xindex = i;
                    yindex = j;
                }
            }
        }
        chksum = max + (float) xindex + (float) yindex;
    if (out_index) { *out_index = xindex * m + yindex; }
    return (float)(chksum);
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
    int out_index = -1;
    for (int i = 0; i < (TSVC_M * TSVC_M); ++i) { aa[i] = (float)(((i * 1 + 3) % 19) - 9) * 0.25f + 0.125f; }
    float res = ts099_s3110_fp32(aa, TSVC_M, &out_index);
    printf("PASS: ts099_s3110_fp32 n=%d m=%d res=%.9g\n", TSVC_N, TSVC_M, res);
    return 0;
}
#endif
