#include <stdint.h>

#include "gemmini_bench.h"

extern void clip0_1(const float *x, float *y, int n);

enum { N = 64, PREFIX = 12 };

int main(void)
{
    static const uint32_t input_bits[PREFIX] = {
        0x80000000u, 0x00000000u, 0x80000001u, 0x00000001u,
        0xbf800000u, 0x3f7fffffu, 0x3f800000u, 0x3f800001u,
        0xff7fffffu, 0x7f7fffffu, 0x3e800000u, 0xc0200000u
    };
    static const uint32_t expected_bits[PREFIX] = {
        0x80000000u, 0x00000000u, 0x00000000u, 0x00000001u,
        0x00000000u, 0x3f7fffffu, 0x3f800000u, 0x3f800000u,
        0x00000000u, 0x3f800000u, 0x3e800000u, 0x00000000u
    };
    float input[N], output[N];

    for (int i = 0; i < PREFIX; ++i) {
        input[i] = gemmini_u32_to_f32(input_bits[i]);
    }
    for (int i = PREFIX; i < N; ++i) {
        input[i] = (float)((47 * i) % 101 - 39) / 33.0f;
    }
    for (int i = 0; i < N; ++i) {
        output[i] = -1.0f;
    }

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    clip0_1(input, output, N);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    int nan_or_inf = 0;
    for (int i = 0; i < N; ++i) {
        uint32_t expected;
        if (i < PREFIX) {
            expected = expected_bits[i];
        } else {
            const int numerator = (47 * i) % 101 - 39;
            const int clipped = numerator < 0 ? 0 : (numerator > 33 ? 33 : numerator);
            expected = gemmini_f32_to_u32((float)clipped / 33.0f);
        }
        mismatch += gemmini_f32_to_u32(output[i]) != expected;
        nan_or_inf += !gemmini_is_finite_f32(output[i]);
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw04_clip0_1", "rocket_scalar",
                               "FP32 clip to [0,1] (n=64)",
                               "item", N, cycles, instret, cycles, instret,
                               mismatch, nan_or_inf, 0u,
                               "same-source ref_c/case_world/cw04_l1_clip0_1.c on Rocket RV64GC");
}
