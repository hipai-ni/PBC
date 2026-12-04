/* 同源链接 ref_c/aihot_fp32/ah18_safety_softmax.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void safety_softmax_fp32(const float *in, float *out, int rows, int cols);

enum { ROWS = 4, COLS = 16, N = 64 };
static float X_fp[N], Y_out[N];
static const uint32_t Y_ref_bits[64] = {
    0x3caab8d2u, 0x3cc1740cu, 0x3cdb3619u, 0x3cf86623u, 0x3d0cbc88u, 0x3d1f79adu, 0x3d34b58du, 0x3d4cc535u,
    0x3d680901u, 0x3d837714u, 0x3d94f834u, 0x3da8cdfau, 0x3dbf47dau, 0x3dd8bfd8u, 0x3df59bf7u, 0x3e0b27e7u,
    0x3e1ae1beu, 0x3ca7b013u, 0x3cbe03e2u, 0x3cd750bdu, 0x3cf3fbfbu, 0x3d0a3c37u, 0x3d1ca419u, 0x3d317f5eu,
    0x3d49218cu, 0x3d63e94du, 0x3d8120f1u, 0x3d92526cu, 0x3da5cdf5u, 0x3dbbe192u, 0x3dd4e5b0u, 0x3df13e80u,
    0x3e069273u, 0x3e187d79u, 0x3ca5192eu, 0x3cbb14b9u, 0x3cd3fd90u, 0x3cf03779u, 0x3d0819c0u, 0x3d1a38e0u,
    0x3d2ec1b1u, 0x3d460672u, 0x3d606456u, 0x3d7e44f5u, 0x3d900ffeu, 0x3da33e82u, 0x3db8fad9u, 0x3dd19c13u,
    0x3dea5358u, 0x3e04c349u, 0x3e1670a3u, 0x3ca2e0f3u, 0x3cb890d6u, 0x3cd123f2u, 0x3cecfcb5u, 0x3d064553u,
    0x3d182614u, 0x3d2c6839u, 0x3d435ce4u, 0x3d5d6008u, 0x3d7ad9d3u, 0x3d8e202au, 0x3da10ca9u, 0x3db67e31u
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N; ++i) { X_fp[i] = (float)(i % 17 - 8) * 0.125f; Y_out[i] = 0.0f; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    safety_softmax_fp32(X_fp, Y_out, ROWS, COLS);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah18_safety_softmax", "rocket_scalar", "4x16 FP32 safety softmax (64 inputs)",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah18_safety_softmax.c on Rocket RV64GC FPU");
}
