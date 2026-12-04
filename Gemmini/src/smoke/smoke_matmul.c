/*
 * smoke_matmul.c
 * Gemmini 16x16 INT8 脉动阵列原生冒烟基线（对齐 s202/tests/matmul_smoke.c），
 * 输入与输出均为原生 int8_t，无需额外量化/解包，故 E2E_CYCLES == CYCLES。
 */
#include <stdint.h>
#include <stdio.h>

#ifndef GEMMINI_USE_ROCC
#define GEMMINI_USE_ROCC
#endif
#include "gemmini_bench.h"

#ifndef MAT_DIM
#define MAT_DIM 16
#endif

static elem_t A[MAT_DIM][MAT_DIM] row_align(1);
static elem_t B[MAT_DIM][MAT_DIM] row_align(1);
static elem_t C[MAT_DIM][MAT_DIM] row_align(1);

int main(void)
{
    int i, j;
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;

    gemmini_flush(0);

    for (i = 0; i < MAT_DIM; i++) {
        for (j = 0; j < MAT_DIM; j++) {
            A[i][j] = (elem_t)((i + j) % 3);
            B[i][j] = (elem_t)(i == j ? 1 : 0);
            C[i][j] = (elem_t)(-1);
        }
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    tiled_matmul_auto(MAT_DIM, MAT_DIM, MAT_DIM,
                      (const elem_t *)A, (const elem_t *)B,
                      NULL, (elem_t *)C,
                      MAT_DIM, MAT_DIM, MAT_DIM, MAT_DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      false, false,
                      0,
                      WS);
    gemmini_fence();
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    for (i = 0; i < MAT_DIM; i++) {
        for (j = 0; j < MAT_DIM; j++) {
            if (C[i][j] != A[i][j]) {
                if (mismatch < 8) {
                    printf("mismatch C[%d][%d]=%d expect=%d\n",
                           i, j, (int)C[i][j], (int)A[i][j]);
                }
                mismatch++;
            }
        }
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("smoke_matmul",
                               "gemmini_rocc",
                               "16x16x16 INT8 matmul (C=A*I)",
                               "MAC",
                               (uint64_t)MAT_DIM * (uint64_t)MAT_DIM * (uint64_t)MAT_DIM,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "tiled_matmul_auto WS INT8 smoke baseline (native int8, E2E==kernel)");
}
