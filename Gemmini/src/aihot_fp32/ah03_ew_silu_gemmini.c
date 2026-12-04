/* 同源链接 ref_c/aihot_fp32/ah03_ew_silu.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void ew_silu_fp32(const float *x, float *y, int n);

enum { N = 64 };
static float X_fp[N], Y_out[N];
static const uint32_t Y_ref_bits[64] = {
    0xbd9357d1u, 0xbda15b89u, 0xbdb07759u, 0xbdc0b519u, 0xbdd21c2eu, 0xbde4b0b6u, 0xbdf8729fu, 0xbe06ae44u,
    0xbe11b139u, 0xbe1d382au, 0xbe293439u, 0xbe3590c5u, 0xbe42326bu, 0xbe4ef5fcu, 0xbe5baf67u, 0xbe6828a3u,
    0xbe7420a9u, 0xbe7f4a96u, 0xbe84a679u, 0xbe88e0b1u, 0xbe8c1a51u, 0xbe8e1396u, 0xbe8e8731u, 0xbe8d2b41u,
    0xbe89b2b1u, 0xbe83ceedu, 0xbe766408u, 0xbe5f2206u, 0xbe414d03u, 0xbe1c6a81u, 0xbde02a67u, 0xbd700554u,
    0x00000000u, 0x3d87fd57u, 0x3e0feacdu, 0x3e639580u, 0x3e9f597fu, 0x3ed06efeu, 0x3f0266feu, 0x3f1e1889u,
    0x3f3b26a8u, 0x3f596a60u, 0x3f78bc68u, 0x3f8c7b1bu, 0x3f9cf96bu, 0x3fadc7d4u, 0x3fbed661u, 0x3fd016adu,
    0x3fe17beau, 0x3ff2faecu, 0x40024509u, 0x400b10a0u, 0x4013dcd9u, 0x401ca6f3u, 0x40256cbcu, 0x402e2c7du,
    0x4036e4edu, 0x403f951bu, 0x40483c6au, 0x4050da7bu, 0x40596f1fu, 0x4061fa57u, 0x406a7c45u, 0x4072f524u
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N; ++i) { X_fp[i] = (float)(i - N / 2) * 0.125f; Y_out[i] = 0.0f; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    ew_silu_fp32(X_fp, Y_out, N);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah03_ew_silu", "rocket_scalar", "N=64 FP32 SiLU",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah03_ew_silu.c on Rocket RV64GC FPU (libm tol=1e-5)");
}
