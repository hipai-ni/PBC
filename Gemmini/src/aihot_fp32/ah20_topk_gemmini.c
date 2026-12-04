/* 同源链接 ref_c/aihot_fp32/ah20_topk.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void topk_fp32(const float *in, float *out_val, int *out_idx, int rows, int cols, int k);

enum { ROWS = 16, COLS = 16, TOPK = 8 };
static float X_fp[ROWS * COLS], VAL_out[ROWS * TOPK];
static int IDX_out[ROWS * TOPK];
static const uint32_t VAL_ref_bits[128] = {
    0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3e800000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e000000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x00000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u,
    0x3f800000u, 0x3f600000u, 0x3f400000u, 0x3f200000u, 0x3f000000u, 0x3ec00000u, 0x3e800000u, 0x3e000000u
};
static const int IDX_ref[128] = {
    15, 14, 13, 12, 11, 10, 9, 8,
    0, 15, 14, 13, 12, 11, 10, 9,
    1, 0, 15, 14, 13, 12, 11, 10,
    2, 1, 0, 15, 14, 13, 12, 11,
    3, 2, 1, 0, 15, 14, 13, 12,
    4, 3, 2, 1, 0, 15, 14, 13,
    5, 4, 3, 2, 1, 0, 15, 14,
    6, 5, 4, 3, 2, 1, 0, 15,
    7, 6, 5, 4, 3, 2, 1, 0,
    8, 7, 6, 5, 4, 3, 2, 1,
    9, 8, 7, 6, 5, 4, 3, 2,
    10, 9, 8, 7, 6, 5, 4, 3,
    11, 10, 9, 8, 7, 6, 5, 4,
    12, 11, 10, 9, 8, 7, 6, 5,
    13, 12, 11, 10, 9, 8, 7, 6,
    14, 13, 12, 11, 10, 9, 8, 7
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < ROWS * COLS; ++i) X_fp[i] = (float)(i % 17 - 8) * 0.125f;
    for (i = 0; i < ROWS * TOPK; ++i) { VAL_out[i] = 0.0f; IDX_out[i] = -1; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    topk_fp32(X_fp, VAL_out, IDX_out, ROWS, COLS, TOPK);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < ROWS * TOPK; ++i) {
        if (gemmini_check_f32(VAL_out[i], gemmini_u32_to_f32(VAL_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
        if (IDX_out[i] != IDX_ref[i]) mismatch++;
    }
    return gemmini_emit_report("ah20_topk", "rocket_scalar", "16x16 K=8 FP32 TopK (256 inputs)",
                               "item", ROWS * COLS, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah20_topk.c on Rocket RV64GC FPU");
}
