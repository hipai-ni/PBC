/* 同源链接 ref_c/aihot_fp32/ah06_argmax.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void argmax_fp32(const float *in, int *idx, int rows, int cols);

enum { ROWS = 8, COLS = 8 };
static float X_fp[ROWS * COLS];
static int IDX_out[ROWS];
static const int IDX_ref[8] = {
    7, 7, 0, 7, 1, 7, 2, 7
};

int main(void)
{
    int i, mismatch = 0;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < ROWS * COLS; ++i) X_fp[i] = (float)(i % 17 - 8) * 0.125f;
    for (i = 0; i < ROWS; ++i) IDX_out[i] = -1;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    argmax_fp32(X_fp, IDX_out, ROWS, COLS);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < ROWS; ++i) {
        if (IDX_out[i] != IDX_ref[i]) mismatch++;
    }
    return gemmini_emit_report("ah06_argmax", "rocket_scalar", "8x8 FP32 row argmax (64 inputs)",
                               "item", ROWS * COLS, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah06_argmax.c on Rocket RV64GC FPU");
}
