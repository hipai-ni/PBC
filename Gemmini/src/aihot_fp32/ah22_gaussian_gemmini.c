/* 同源链接 ref_c/aihot_fp32/ah22_gaussian.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void gaussian_fp32(float *out, int n, uint32_t seed, float min_uniform);

enum { N = 64 };
static float Y_out[N];
static const uint32_t Y_ref_bits[64] = {
    0xbc01ec1du, 0xbf211e36u, 0x3f2cbc64u, 0x3f208d28u, 0xbfdbeb6eu, 0x3f06623eu, 0x3f012182u, 0xbf38f641u,
    0xbed1adc3u, 0x3fcfa100u, 0xbf49f939u, 0xbebf7c1fu, 0x3f3c9f29u, 0x3e53f065u, 0xbfbfd3ebu, 0x3f802944u,
    0x3e77e23bu, 0xbf38171eu, 0xbcc4d43bu, 0x3fad0c75u, 0xbf9516a1u, 0xbdd64adcu, 0x3f2be3eeu, 0xbe0a80e3u,
    0xbf97ee96u, 0x3fa4140au, 0x3f85e497u, 0xbf189d52u, 0x3e88edf1u, 0x3f812f32u, 0xbfad6726u, 0xbf0d524fu,
    0x3efd7dccu, 0xbebd4ec2u, 0xbf5318d3u, 0x3fb15e1bu, 0x3e39a838u, 0xbebc2d6du, 0x3ee14c55u, 0x3f238f04u,
    0xbfb057f5u, 0x3e03139eu, 0x3e49b574u, 0xbef417f0u, 0xbeea7e67u, 0x3faac7dcu, 0xbec7787du, 0xc01347fcu,
    0x3ef503a0u, 0x3e933539u, 0xbfa13542u, 0x3f1b9276u, 0x3fdc6f54u, 0xbee31a68u, 0xbe07fae2u, 0x3f943a5au,
    0xbf48a82fu, 0xbfa8727cu, 0x3ebbd4e4u, 0xba9cb24cu, 0xbf848169u, 0x3f6b2ef8u, 0x3f77424cu, 0xbe6851fdu
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N; ++i) Y_out[i] = 0.0f;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    gaussian_fp32(Y_out, N, 12345u, 1e-7f);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 5e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah22_gaussian", "rocket_scalar", "N=64 FP32 Box-Muller Gaussian",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah22_gaussian.c on Rocket RV64GC FPU (libm tol=5e-5)");
}
