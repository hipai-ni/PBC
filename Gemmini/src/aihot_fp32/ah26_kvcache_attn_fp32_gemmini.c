/*
 * Scalar benchmark of the current FP32 GQA Decode contract. The timed
 * fixture is identical to the original C main. Its V formula gives -0.5
 * in every entry, so the mathematical output is constant. An additional
 * nonconstant-V fixture checks head grouping and attention weights outside
 * the timed interval. Its golden values are independently generated from
 * binary32 inputs using double precision dot products and causal-free
 * softmax, rounded to binary32 only at the output.
 */
#include <stdint.h>

#include "gemmini_bench.h"

extern int kvcache_attn_gqa_fp32(const float *Q, const float *K_cache,
                               const float *V_cache, float *O, int B, int H_q,
                               int H_kv, int KV_max, int kv_len, int Dh,
                               float scale);

enum {
    BATCH = 2,
    QUERY_HEADS = 4,
    KV_HEADS = 2,
    KV_MAX = 16,
    VALID_TOKENS = 16,
    HEAD_DIM = 16,
    QUERY_WORDS = BATCH * QUERY_HEADS * HEAD_DIM,
    CACHE_WORDS = BATCH * KV_HEADS * KV_MAX * HEAD_DIM,
    WORK_MAC = 2 * BATCH * QUERY_HEADS * VALID_TOKENS * HEAD_DIM
};

static float q_fp[QUERY_WORDS], o_fp[QUERY_WORDS];
static float k_fp[CACHE_WORDS], v_fp[CACHE_WORDS];

static const uint32_t diagnostic_ref_bits[QUERY_WORDS] = {
    0xbd80dc27u, 0x3d1041e0u, 0xbc36a4c5u, 0xbcef8ae0u, 0x3da44e61u, 0xbda9ee7au, 0x3c1fe777u, 0x3cbfc633u,
    0xbcf8c478u, 0x3d5bc912u, 0x3c51cf65u, 0xbc4f613au, 0x3c6917a8u, 0xbd80dc27u, 0x3d1041e0u, 0xbc36a4c5u,
    0xbd7da6c3u, 0x3d4434cfu, 0xbd728a29u, 0xbce90b27u, 0x3d8e74a0u, 0xbd8ff4b3u, 0x3cf40485u, 0x3d6934d9u,
    0xbd530a4eu, 0x3d8aeedau, 0xbd31b19cu, 0x3b5a03fdu, 0x3d2188b1u, 0xbd7da6c3u, 0x3d4434cfu, 0xbd728a29u,
    0x3d245f88u, 0xbca87851u, 0x3c2bd6b9u, 0x3cc711dcu, 0xbd279d4fu, 0x3c9d89d0u, 0xbcf429b0u, 0xbcc0083fu,
    0x3d87f0ceu, 0xbd5128f1u, 0x3be11769u, 0x3d2886fau, 0xbd2f1330u, 0x3d245f88u, 0xbca87851u, 0x3c2bd6b9u,
    0x3d85c814u, 0x3c1eb3c6u, 0xbbfd9841u, 0x3ca0282du, 0xbd964917u, 0x3d219772u, 0xbc64324bu, 0xbd013489u,
    0x3dbdc601u, 0xbdc7d116u, 0x3c8ff90bu, 0x3cbbd6e4u, 0xbd30341du, 0x3d85c814u, 0x3c1eb3c6u, 0xbbfd9841u,
    0xbd92214bu, 0x3c509065u, 0x3d019228u, 0xbd00b7cbu, 0x3d469018u, 0xbbaf3ec1u, 0xbbada3e7u, 0x3c23cdaau,
    0xbd866f3eu, 0x3d42f925u, 0xbcf4addcu, 0xbc0d46c7u, 0x3d897575u, 0xbd92214bu, 0x3c509065u, 0x3d019228u,
    0xbd5c468cu, 0x3c3d06f0u, 0x3d0e9474u, 0xbd3aecdfu, 0x3d374c84u, 0xbc77003cu, 0x3bb07d1bu, 0x3c7c0df3u,
    0xbd15e943u, 0x3c9e3df6u, 0xbcc0dfb1u, 0xbcd1c93au, 0x3d8d6e31u, 0xbd5c468cu, 0x3c3d06f0u, 0x3d0e9474u,
    0x3d00a608u, 0xbd6e98d0u, 0xbcad576cu, 0x3db278b7u, 0xbd5fb3f0u, 0x3d0d9fb0u, 0x3bc7dffau, 0xbcc89419u,
    0x3d3e89fdu, 0xbcc232a4u, 0x3c9f7776u, 0xbbcb5bfbu, 0xbd16b18au, 0x3d00a608u, 0xbd6e98d0u, 0xbcad576cu,
    0x3d0e3606u, 0xbc7f2495u, 0xbc0d7faau, 0x3d89345du, 0xbd8f782fu, 0x3b3b5976u, 0x3d07da8bu, 0xbcf6435fu,
    0x3d377324u, 0x3c36eb4cu, 0xbc812ad0u, 0x3c0de88fu, 0xbd7f0679u, 0x3d0e3606u, 0xbc7f2495u, 0xbc0d7faau,
};

static float fixture_value(int index, int multiplier, int offset)
{
    return (float)((index * multiplier + offset) % 13 - 6) * 0.1f;
}

static void prepare_fixture(int v_multiplier)
{
    for (int i = 0; i < QUERY_WORDS; ++i) {
        q_fp[i] = fixture_value(i, 7, 3);
        o_fp[i] = -3.0f;
    }
    for (int i = 0; i < CACHE_WORDS; ++i) {
        k_fp[i] = fixture_value(i, 11, 5);
        v_fp[i] = fixture_value(i, v_multiplier, 1);
    }
}

static int check_fixture(int v_multiplier, const uint32_t *output_ref,
                         float *max_err, int *nan_or_inf)
{
    int mismatch = 0;
    for (int i = 0; i < QUERY_WORDS; ++i) {
        float ref = output_ref ? gemmini_u32_to_f32(output_ref[i]) : -0.5f;
        mismatch += gemmini_check_f32(o_fp[i], ref, 1e-5f, max_err, nan_or_inf);
        mismatch += gemmini_f32_to_u32(q_fp[i])
                    != gemmini_f32_to_u32(fixture_value(i, 7, 3));
        *nan_or_inf += !gemmini_is_finite_f32(q_fp[i]);
    }
    for (int i = 0; i < CACHE_WORDS; ++i) {
        mismatch += gemmini_f32_to_u32(k_fp[i])
                    != gemmini_f32_to_u32(fixture_value(i, 11, 5));
        mismatch += gemmini_f32_to_u32(v_fp[i])
                    != gemmini_f32_to_u32(fixture_value(i, v_multiplier, 1));
        *nan_or_inf += !gemmini_is_finite_f32(k_fp[i]);
        *nan_or_inf += !gemmini_is_finite_f32(v_fp[i]);
    }
    return mismatch;
}

int main(void)
{
    int nan_or_inf = 0;
    float max_err = 0.0f;
    prepare_fixture(13);

    uint64_t t0 = gemmini_rdcycle(), i0 = gemmini_rdinstret();
    int rc = kvcache_attn_gqa_fp32(q_fp, k_fp, v_fp, o_fp, BATCH, QUERY_HEADS,
                                   KV_HEADS, KV_MAX, VALID_TOKENS - 1, HEAD_DIM, 0.25f);
    uint64_t i1 = gemmini_rdinstret(), t1 = gemmini_rdcycle();

    int mismatch = (rc != 0);
    mismatch += check_fixture(13, NULL, &max_err, &nan_or_inf);

    /* Untimed validation with varying V values; preserve the benchmark input. */
    prepare_fixture(5);
    rc = kvcache_attn_gqa_fp32(q_fp, k_fp, v_fp, o_fp, BATCH, QUERY_HEADS,
                              KV_HEADS, KV_MAX, VALID_TOKENS - 1, HEAD_DIM, 0.25f);
    mismatch += (rc != 0);
    mismatch += check_fixture(5, diagnostic_ref_bits, &max_err, &nan_or_inf);

    /* Matrix products only: 2048 QK + 2048 PV. */
    return gemmini_emit_report("ah26_kvcache_attn", "rocket_scalar",
                               "B2/Hq4/Hkv2/KV16/Dh16 FP32 GQA Decode (4096 MAC)",
                               "product", WORK_MAC, t1 - t0, i1 - i0,
                               t1 - t0, i1 - i0, mismatch, nan_or_inf,
                               gemmini_abs_f32_to_u32_e6(max_err),
                               "current source FP32 GQA; default fixture timed, nonconstant V independently checked");
}
