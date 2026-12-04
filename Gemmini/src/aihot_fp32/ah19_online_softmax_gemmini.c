/* 同源链接 ref_c/aihot_fp32/ah19_online_softmax.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void online_softmax_fp32(const float *in, float *out, int cols, int chunk);

enum { COLS = 32, CHUNK = 8 };
static float X_fp[COLS], Y_out[COLS];
static const uint32_t Y_ref_bits[32] = {
    0x3b22cdf0u, 0x3b387b4bu, 0x3b510b8au, 0x3b6ce10cu, 0x3b8635a7u, 0x3b981452u, 0x3bac5418u, 0x3bc34617u,
    0x3bdd4631u, 0x3bfabc8bu, 0x3c0e0f94u, 0x3c20f9dcu, 0x3c3668e3u, 0x3c4eb282u, 0x3c6a37feu, 0x3c84b3cau,
    0x3c965f14u, 0x3caa64a3u, 0x3cc114a9u, 0x3cdaca01u, 0x3cf7eba6u, 0x3d0c7723u, 0x3d1f2b09u, 0x3d345c71u,
    0x3d4c603bu, 0x3d679696u, 0x3d833641u, 0x3d94aebfu, 0x3da87abeu, 0x3dbee988u, 0x3dd854f7u, 0x3df522dbu
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < COLS; ++i) { X_fp[i] = (float)i * 0.125f; Y_out[i] = 0.0f; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    online_softmax_fp32(X_fp, Y_out, COLS, CHUNK);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < COLS; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah19_online_softmax", "rocket_scalar", "cols=32 chunk=8 FP32 online softmax",
                               "item", COLS, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah19_online_softmax.c on Rocket RV64GC FPU");
}
