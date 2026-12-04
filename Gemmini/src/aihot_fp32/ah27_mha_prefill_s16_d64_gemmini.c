/*
 * Candidate S16/D64/H4 scalar baseline for the current MHA Prefill shape.
 * Same reference C entry and dyadic periodic input formula as the S8 driver.
 * Golden values were independently computed from the mathematical definition
 * using double-precision matrix products and causal softmax, then rounded once
 * to binary32. K/V projections are exact multiples of 1/512 for this fixture.
 * The weight formulas make columns periodic modulo 11 (K), 13 (V), and 5 (Y);
 * the tables store one period per token without dropping any checked outputs.
 */
#include <stdint.h>

#include "gemmini_bench.h"

extern void mha_prefill_fp32(const float *x, const float *wq, const float *wk,
                             const float *wv, const float *wo, float *k_cache,
                             float *v_cache, float *y, int seq_len, int d_model,
                             int num_heads, int kv_max, float score_scale);

enum {
    SEQ_LEN = 16,
    D_MODEL = 64,
    HEADS = 4,
    HEAD_DIM = D_MODEL / HEADS,
    KV_MAX = 32,
    CAUSAL_PAIRS = SEQ_LEN * (SEQ_LEN + 1) / 2,
    WORK_MAC = 4 * SEQ_LEN * D_MODEL * D_MODEL + 2 * CAUSAL_PAIRS * D_MODEL
};

static float x_fp[SEQ_LEN * D_MODEL], y_out[SEQ_LEN * D_MODEL];
static float wq_fp[D_MODEL * D_MODEL], wk_fp[D_MODEL * D_MODEL];
static float wv_fp[D_MODEL * D_MODEL], wo_fp[D_MODEL * D_MODEL];
static float k_cache[HEADS * KV_MAX * HEAD_DIM], v_cache[HEADS * KV_MAX * HEAD_DIM];

static const int16_t k_ref_num[SEQ_LEN][11] = {
    { 14, 27, -48, -101, -33, 57, 59, 61, -3, -56, 23 },
    { -91, -73, 66, 18, 91, -23, -16, 68, 9, 38, -87 },
    { -6, -21, -124, 4, 44, 106, 80, -1, -93, -20, 31 },
    { -73, 31, 47, 85, 35, 7, 100, 6, 33, -116, -155 },
    { 107, 7, 28, 71, 26, 3, -108, -120, -88, 54, 20 },
    { 40, 78, 28, 0, -116, -1, 26, 20, -19, -80, 24 },
    { 11, -3, 104, 24, 65, -81, -106, -87, 31, -5, 47 },
    { 58, 49, -48, -123, -77, -9, -29, 72, -14, 32, 89 },
    { -104, -13, -10, 15, -48, -89, -9, 60, 74, 88, 36 },
    { 57, -75, -86, -75, 57, 2, 68, -9, -9, 68, 2 },
    { -48, 15, -10, -13, -104, 36, 88, 74, 60, -9, -89 },
    { -77, -123, -48, 49, 58, 89, 32, -14, 72, -29, -9 },
    { 65, 24, 104, -3, 11, 47, -5, 31, -87, -106, -81 },
    { -116, 0, 28, 78, 40, 24, -80, -19, 20, 26, -1 },
    { 26, 71, 28, 7, 107, 20, 54, -88, -120, -108, 3 },
    { 35, 85, 47, 31, -73, -155, -116, 33, 6, 100, 7 },
};
static const int16_t v_ref_num[SEQ_LEN][13] = {
    { 59, 82, 40, -67, -239, -229, -37, 90, 152, 149, 81, -52, -29 },
    { -1, 110, 156, 137, 53, 151, 184, 152, 55, -107, -334, -379, -177 },
    { 243, 157, 6, -210, -244, -96, -13, 5, -42, -154, -84, 168, 264 },
    { -26, -119, -277, -253, -47, 94, 170, 181, 127, 8, 71, 69, 2 },
    { 104, 99, 29, 141, 188, 170, 87, -61, -274, -305, -154, -68, 44 },
    { 101, -139, -197, -73, -14, -20, -91, -227, -181, 47, 210, 308, 276 },
    { -339, -301, -81, 74, 164, 189, 149, 44, 121, 133, 80, -38, -195 },
    { -19, 107, 168, 164, 95, -39, -238, -255, -90, 10, 45, 15, 37 },
    { -98, 2, 37, 7, -88, -248, -226, -22, 117, 191, 200, 144, -16 },
    { -139, 30, 134, 173, 147, 56, 147, 173, 134, 30, -139, -373, -373 },
    { 200, 191, 117, -22, -226, -248, -88, 7, 37, 2, -98, -16, 144 },
    { 45, 10, -90, -255, -238, -39, 95, 164, 168, 107, -19, 37, 15 },
    { 80, 133, 121, 44, 149, 189, 164, 74, -81, -301, -339, -195, -38 },
    { 210, 47, -181, -227, -91, -20, -14, -73, -197, -139, 101, 276, 308 },
    { -154, -305, -274, -61, 87, 170, 188, 141, 29, 99, 104, 44, -68 },
    { 71, 8, 127, 181, 170, 94, -47, -253, -277, -119, -26, 2, 69 },
};
static const uint32_t y_ref_bits[SEQ_LEN][5] = {
    { 0xbae80000u, 0x00000000u, 0x3ae80000u, 0x3b680000u, 0xbb680000u },
    { 0xbbc8c0b7u, 0xb95f6ea7u, 0x3bc816a7u, 0x3c4e6fb9u, 0xbc4a9cf6u },
    { 0x3a973529u, 0x39653f2bu, 0xba8a3cd3u, 0xbb1b09c0u, 0x3b0639a3u },
    { 0x3a575773u, 0x350601f8u, 0xba4d7c7bu, 0xbae636a3u, 0x3ae13867u },
    { 0x3ab15794u, 0xb7e21413u, 0xbaab6fe1u, 0xbb256ebcu, 0x3b243f0au },
    { 0x3b81ae3cu, 0xb91bb47fu, 0xbb85f570u, 0xbbf983c6u, 0x3c015450u },
    { 0x3acbcd5au, 0x38a42820u, 0xbac7b21cu, 0xbb5114dau, 0x3b49e5fau },
    { 0x3ae8ab58u, 0x388ade88u, 0xbadf94e8u, 0xbb616b60u, 0x3b588934u },
    { 0x3abc7f25u, 0xb95b09bdu, 0xbabc37adu, 0xbb317fedu, 0x3b3f0ccdu },
    { 0xba88da64u, 0xb84d826bu, 0x3a8d18f9u, 0x3b07a3d7u, 0xbb068d18u },
    { 0xb950953fu, 0x38b5dbd9u, 0x398e2e85u, 0x395c1193u, 0xb9c163a5u },
    { 0x38c07961u, 0xb8bfb9ccu, 0xb8b6f1e6u, 0xb709b887u, 0x38c76962u },
    { 0xb8a3bd04u, 0xb904e053u, 0x388d038eu, 0x39c4c8ccu, 0xb979548au },
    { 0x3a5e0c9fu, 0xb8575768u, 0xba6a2c32u, 0xbb08a67fu, 0x3b0f0bc1u },
    { 0x3a6c3a06u, 0x3901d179u, 0xba58dbddu, 0xbae889f9u, 0x3acea0b5u },
    { 0x3a90314fu, 0x384aa504u, 0xba8c2133u, 0xbb0c0f69u, 0x3b06dcc7u },
};

/* Distinguish every cache word and the K/V arrays, as in the current checker. */
static float cache_sentinel(int index, int is_value)
{
    float magnitude = (float)(2 + is_value) + (float)index * (1.0f / 8192.0f);
    return (index % 2) ? -magnitude : magnitude;
}

int main(void)
{
    int mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;

    for (int i = 0; i < SEQ_LEN * D_MODEL; ++i) {
        x_fp[i] = (float)(i % 19 - 9) * 0.0625f;
        y_out[i] = -3.0f;
    }
    for (int i = 0; i < D_MODEL * D_MODEL; ++i) {
        wq_fp[i] = (float)(i % 7 - 3) * 0.03125f;
        wk_fp[i] = (float)(i % 11 - 5) * 0.03125f;
        wv_fp[i] = (float)(i % 13 - 6) * 0.03125f;
        wo_fp[i] = (float)(i % 5 - 2) * 0.03125f;
    }
    for (int i = 0; i < HEADS * KV_MAX * HEAD_DIM; ++i) {
        k_cache[i] = cache_sentinel(i, 0);
        v_cache[i] = cache_sentinel(i, 1);
    }

    uint64_t t0 = gemmini_rdcycle(), i0 = gemmini_rdinstret();
    mha_prefill_fp32(x_fp, wq_fp, wk_fp, wv_fp, wo_fp, k_cache, v_cache, y_out,
                     SEQ_LEN, D_MODEL, HEADS, KV_MAX, 0.25f);
    uint64_t i1 = gemmini_rdinstret(), t1 = gemmini_rdcycle();

    for (int m = 0; m < SEQ_LEN; ++m) {
        for (int j = 0; j < D_MODEL; ++j) {
            mismatch += gemmini_check_f32(y_out[m * D_MODEL + j],
                gemmini_u32_to_f32(y_ref_bits[m][j % 5]),
                1e-5f, &max_err, &nan_or_inf);
        }
    }
    for (int h = 0; h < HEADS; ++h) {
        for (int n = 0; n < KV_MAX; ++n) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                int ci = (h * KV_MAX + n) * HEAD_DIM + d;
                int j = h * HEAD_DIM + d;
                if (n < SEQ_LEN) {
                    float k_expected = (float)k_ref_num[n][j % 11] / 512.0f;
                    float v_expected = (float)v_ref_num[n][j % 13] / 512.0f;
                    mismatch += gemmini_check_f32(k_cache[ci], k_expected,
                                                 0.0f, &max_err, &nan_or_inf);
                    mismatch += gemmini_check_f32(v_cache[ci], v_expected,
                                                 0.0f, &max_err, &nan_or_inf);
                } else {
                    mismatch += !gemmini_is_finite_f32(k_cache[ci])
                              || gemmini_f32_to_u32(k_cache[ci])
                                 != gemmini_f32_to_u32(cache_sentinel(ci, 0));
                    mismatch += !gemmini_is_finite_f32(v_cache[ci])
                              || gemmini_f32_to_u32(v_cache[ci])
                                 != gemmini_f32_to_u32(cache_sentinel(ci, 1));
                    nan_or_inf += !gemmini_is_finite_f32(k_cache[ci]);
                    nan_or_inf += !gemmini_is_finite_f32(v_cache[ci]);
                }
            }
        }
    }

    /* 279552 projection/QK/PV MACs; 544 score-scaling multiplications excluded. */
    return gemmini_emit_report("ah27_mha_prefill_s16_d64", "rocket_scalar",
                               "S16/D64/H4/KV_MAX32 FP32 MHA Prefill (279552 MAC + 544 score scales)",
                               "product", WORK_MAC, t1 - t0, i1 - i0,
                               t1 - t0, i1 - i0, mismatch, nan_or_inf,
                               gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source FP32 candidate; Y and all K/V cache words checked");
}
