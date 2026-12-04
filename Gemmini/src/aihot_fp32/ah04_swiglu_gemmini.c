/* 同源链接 ref_c/aihot_fp32/ah04_swiglu.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void swiglu_fp32(const float *a, const float *b, float *y, int n);

enum { N = 64 };
static float A_fp[N], B_fp[N], Y_out[N];
static const uint32_t Y_ref_bits[64] = {
    0x3e18946au, 0x3e04a679u, 0x3dd2277au, 0x3d8e8731u, 0x3d09b2b1u, 0x80000000u, 0xbcc14d03u, 0xbce02a67u,
    0x00000000u, 0x3d8feacdu, 0x3e472fdfu, 0xbea300beu, 0xbebb26a8u, 0xbeba8d4eu, 0xbe9cf96bu, 0xbe3ed661u,
    0x00000000u, 0xbcf420a9u, 0xbd84a679u, 0xbdd2277au, 0xbe0e8731u, 0xbe2c1f5du, 0x3e19fe85u, 0x3dc14d03u,
    0x3d281fcdu, 0x80000000u, 0xbc8feacdu, 0x00000000u, 0x3d8266feu, 0x3e3b26a8u, 0x3eba8d4eu, 0x3f1cf96bu,
    0x3f6e8bf9u, 0xbf8ced72u, 0x3df420a9u, 0x3dc6f9b6u, 0x3d8c1a51u, 0x3d0e8731u, 0x80000000u, 0xbcf66408u,
    0xbd414d03u, 0xbd281fcdu, 0x00000000u, 0x3db3e580u, 0xbe472fdfu, 0xbe8266feu, 0xbe8c5cfeu, 0xbe78bc68u,
    0xbe1cf96bu, 0x00000000u, 0x3e617beau, 0xbd7420a9u, 0xbdc6f9b6u, 0xbe0c1a51u, 0xbe3228fdu, 0x3e2c1f5du,
    0x3df66408u, 0x3d90f9c2u, 0x3ce02a67u, 0x80000000u, 0x00000000u, 0x3d1f597fu, 0x3e0266feu, 0x3e8c5cfeu
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N; ++i) {
        A_fp[i] = (float)(i % 17 - 8) * 0.25f;
        B_fp[i] = (float)(i % 11 - 5) * 0.125f;
        Y_out[i] = 0.0f;
    }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    swiglu_fp32(A_fp, B_fp, Y_out, N);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah04_swiglu", "rocket_scalar", "N=64 FP32 SwiGLU",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah04_swiglu.c on Rocket RV64GC FPU (libm tol=1e-5)");
}
