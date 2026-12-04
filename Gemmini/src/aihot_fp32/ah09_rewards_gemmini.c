/* 同源链接 ref_c/aihot_fp32/ah09_rewards.c (-DAIHOT_NO_MAIN) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void rewards_fp32(const float *scores, float *rewards, int g, float eps);

enum { G = 64 };
static float S_fp[G], R_out[G];
static const uint32_t R_ref_bits[64] = {
    0xbfcc6371u, 0xbfb1791cu, 0xbf968ec8u, 0xbf7748e7u, 0xbf41743eu, 0xbf0b9f96u, 0xbeab95dau, 0xbdffb222u,
    0x3daef324u, 0x3e97661bu, 0x3f0187b6u, 0x3f375c5fu, 0x3f6d3108u, 0x3f9182d8u, 0x3fac6d2du, 0x3fc75781u,
    0x3fe241d5u, 0xbfcc6371u, 0xbfb1791cu, 0xbf968ec8u, 0xbf7748e7u, 0xbf41743eu, 0xbf0b9f96u, 0xbeab95dau,
    0xbdffb222u, 0x3daef324u, 0x3e97661bu, 0x3f0187b6u, 0x3f375c5fu, 0x3f6d3108u, 0x3f9182d8u, 0x3fac6d2du,
    0x3fc75781u, 0x3fe241d5u, 0xbfcc6371u, 0xbfb1791cu, 0xbf968ec8u, 0xbf7748e7u, 0xbf41743eu, 0xbf0b9f96u,
    0xbeab95dau, 0xbdffb222u, 0x3daef324u, 0x3e97661bu, 0x3f0187b6u, 0x3f375c5fu, 0x3f6d3108u, 0x3f9182d8u,
    0x3fac6d2du, 0x3fc75781u, 0x3fe241d5u, 0xbfcc6371u, 0xbfb1791cu, 0xbf968ec8u, 0xbf7748e7u, 0xbf41743eu,
    0xbf0b9f96u, 0xbeab95dau, 0xbdffb222u, 0x3daef324u, 0x3e97661bu, 0x3f0187b6u, 0x3f375c5fu, 0x3f6d3108u
};

int main(void)
{
    int i, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < G; ++i) { S_fp[i] = (float)(i % 17 - 8) * 0.125f; R_out[i] = 0.0f; }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    rewards_fp32(S_fp, R_out, G, 1e-8f);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < G; ++i) {
        if (gemmini_check_f32(R_out[i], gemmini_u32_to_f32(R_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah09_rewards", "rocket_scalar", "G=64 FP32 GRPO rewards norm",
                               "item", G, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ref_c/aihot_fp32/ah09_rewards.c on Rocket RV64GC FPU");
}
