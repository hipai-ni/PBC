/* 同源链接 ref_c/aihot_fp32/ah17_maxpool2d.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void maxpool2d_fp32(const float *in, float *out, int n, int c, int h, int w,
                           int kh, int kw, int sh, int sw);

enum { IN_N = 64, OUT_N = 16 };
static float X_fp[IN_N], Y_out[OUT_N];
static const uint32_t Y_ref_bits[16] = {
    0x3e000000u, 0x3ec00000u, 0x3f200000u, 0x3f600000u, 0x3f800000u, 0x3e800000u, 0x3f000000u, 0x3f400000u,
    0x3f800000u, 0x3e000000u, 0x3ec00000u, 0x3f200000u, 0x3f600000u, 0x3f800000u, 0x3e800000u, 0x3f000000u
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < IN_N; ++i) X_fp[i] = (float)(i % 17 - 8) * 0.125f;
    for (i = 0; i < OUT_N; ++i) Y_out[i] = 0.0f;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    maxpool2d_fp32(X_fp, Y_out, 1, 1, 8, 8, 2, 2, 2, 2);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < OUT_N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah17_maxpool2d", "rocket_scalar", "1x1x8x8 2x2 stride=2 FP32 MaxPool2D (64 inputs)",
                               "item", IN_N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah17_maxpool2d.c on Rocket RV64GC FPU");
}
