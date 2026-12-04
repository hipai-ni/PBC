/* 同源链接 ref_c/aihot_fp32/ah07_cumsum.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void cumsum_fp32(const float *x, float *y, int n);

enum { N = 64 };
static float X_fp[N], Y_out[N];
static const uint32_t Y_ref_bits[64] = {
    0xbf800000u, 0xbff00000u, 0xc0280000u, 0xc0500000u, 0xc0700000u, 0xc0840000u, 0xc08c0000u, 0xc0900000u,
    0xc0900000u, 0xc08c0000u, 0xc0840000u, 0xc0700000u, 0xc0500000u, 0xc0280000u, 0xbff00000u, 0xbf800000u,
    0x00000000u, 0xbf800000u, 0xbff00000u, 0xc0280000u, 0xc0500000u, 0xc0700000u, 0xc0840000u, 0xc08c0000u,
    0xc0900000u, 0xc0900000u, 0xc08c0000u, 0xc0840000u, 0xc0700000u, 0xc0500000u, 0xc0280000u, 0xbff00000u,
    0xbf800000u, 0x00000000u, 0xbf800000u, 0xbff00000u, 0xc0280000u, 0xc0500000u, 0xc0700000u, 0xc0840000u,
    0xc08c0000u, 0xc0900000u, 0xc0900000u, 0xc08c0000u, 0xc0840000u, 0xc0700000u, 0xc0500000u, 0xc0280000u,
    0xbff00000u, 0xbf800000u, 0x00000000u, 0xbf800000u, 0xbff00000u, 0xc0280000u, 0xc0500000u, 0xc0700000u,
    0xc0840000u, 0xc08c0000u, 0xc0900000u, 0xc0900000u, 0xc08c0000u, 0xc0840000u, 0xc0700000u, 0xc0500000u
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N; ++i) { X_fp[i] = (float)(i % 17 - 8) * 0.125f; Y_out[i] = 0.0f; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    cumsum_fp32(X_fp, Y_out, N);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah07_cumsum", "rocket_scalar", "N=64 FP32 prefix cumsum",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah07_cumsum.c on Rocket RV64GC FPU");
}
