#include <stdint.h>

#include "gemmini_bench.h"

extern void Stencil(const float *in, float *out, int h, int w);

enum { H = 6, W = 6 };

int main(void)
{
    /* Default fixture evaluated with separate binary32 rounding after each operation. */
    static const uint32_t expected_bits[H * W] = {
        0xc137b8bbu, 0xc10afaadu, 0xbff5e9e2u, 0x4071c77au, 0xc023eab3u, 0xc1155326u,
        0xc0cc75f7u, 0xc043020cu, 0xbf851eb9u, 0x40ac624fu, 0xbe65604du, 0xbf76ae7au,
        0x3efb2fe7u, 0xbf6ccccdu, 0x3ffef9dau, 0xbfd24dd3u, 0xbf5ba5e0u, 0x4093b98cu,
        0xbf8381d7u, 0x40715810u, 0x40072b01u, 0xbf1ced93u, 0xc08ced91u, 0x3fe631f7u,
        0x3cea4a9au, 0x40b1c28fu, 0x4099cac0u, 0x403f6c8bu, 0xc0ac0831u, 0xc07b9f55u,
        0x40b7dd98u, 0x40caa162u, 0x40c9f55au, 0x40a72ca5u, 0x40448e8bu, 0xbed94af0u
    };
    float input[H * W], output[H * W] = {0.0f};

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const float x = (float)((31 * r * r + 17 * c * c + 7 * r * c) % 211 - 98) * 0.13f;
            const float y = (float)(2 * r - c) * 0.047f;
            input[r * W + c] = x + y;
        }
    }

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    Stencil(input, output, H, W);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    int nan_or_inf = 0;
    for (int i = 0; i < H * W; ++i) {
        mismatch += gemmini_f32_to_u32(output[i]) != expected_bits[i];
        nan_or_inf += !gemmini_is_finite_f32(output[i]);
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw12_stencil", "rocket_scalar",
                               "FP32 2D five-point Jacobi stencil (6x6)",
                               "cell", H * W, cycles, instret, cycles, instret,
                               mismatch, nan_or_inf, 0u,
                               "same-source ref_c/case_world/cw12_Stencil.c on Rocket RV64GC");
}
