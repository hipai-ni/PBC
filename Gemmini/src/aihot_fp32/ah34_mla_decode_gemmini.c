/*
 * Same-source Rocket RV64GC FP32 MLA Batch Decode, using the original
 * ah34_mla_decode.c default fixture (4 requests, 31 historical KV slots).
 * The oracle explicitly expands K/V in host double precision, independently
 * computes the appended normalized Ckv and rotated Kr, and rounds to FP32.
 */
#include <math.h>
#include "gemmini_bench.h"

typedef struct {
    int B, KV_max, kv_len;
    int D, Dcq, Dckv, H, Dh, Dr, Dv;
    float norm_eps, softmax_scale;
} mla_decode_shape;

typedef struct {
    const float *Wdkv, *Wuk, *Wuv, *Wdq, *Wuq, *Wqr, *Wkr, *Wo;
    const float *q_gamma, *kv_gamma;
} mla_decode_weights;

typedef struct {
    float *ckv_cache, *kr_cache;
} mla_decode_kv_cache;

typedef struct {
    float *cq, *qc, *q_abs, *qr, *o_lat, *heads, *scores;
} mla_decode_workspace;

extern int mla_decode_fp32(const float *X, const mla_decode_weights *w,
                           const mla_decode_shape *p, const float *cosv,
                           const float *sinv, mla_decode_kv_cache *cache,
                           mla_decode_workspace *workspace, float *Y);

enum {
    B = 4, KV_MAX = 32, KV_LEN = 31, D = 64,
    DCQ = 24, DCKV = 16, H = 4, DH = 16, DR = 8, DV = 12,
    /* Dot products only: projections, Wuk absorption, QK, PV, Wuv and Wo.
       RMSNorm, RoPE, softmax and scalar multiplications are outside the MAC count. */
    WORK_MAC = B * (D * (DCKV + DR + DCQ)
                + DCQ * H * (DH + DR) + H * DCKV * DH
                + H * (KV_LEN + 1) * (2 * DCKV + DR)
                + H * DV * DCKV + H * DV * D)
};

static float x[B * D], y[B * D];
static float wdkv[D * DCKV], wuk[DCKV * H * DH], wuv[DCKV * H * DV];
static float wdq[D * DCQ], wuq[DCQ * H * DH], wqr[DCQ * H * DR];
static float wkr[D * DR], wo[H * DV * D];
static float q_gamma[DCQ], kv_gamma[DCKV];
static float ckv_cache[B * KV_MAX * DCKV], kr_cache[B * KV_MAX * DR];
static float cosv[B * DR / 2], sinv[B * DR / 2];
static float cq[B * DCQ], qc[B * H * DH], q_abs[B * H * DCKV];
static float qr[B * H * DR], o_lat[B * H * DCKV], heads[B * H * DV];
static float scores[KV_MAX];

static const uint32_t expected_y[B * D] = {
    0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u,
    0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u,
    0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u,
    0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu,
    0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u,
    0x3d37082bu, 0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu,
    0x3ca4f58eu, 0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu,
    0xbd063873u, 0xbd2876d9u, 0xbcf1f0c8u, 0x3a27f73bu, 0x3d1b84e0u, 0x3d37082bu, 0x3ca4f58eu, 0xbd063873u,
    0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au,
    0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au, 0xbc26df05u,
    0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au, 0xbc26df05u, 0xbd300a9au,
    0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u,
    0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u,
    0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu,
    0x3d1fa854u, 0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u,
    0x3cf6824au, 0xbc26df05u, 0xbd300a9au, 0xbd162420u, 0xbc0c4a13u, 0x3cf01f0eu, 0x3d1fa854u, 0x3cf6824au,
    0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau,
    0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau, 0x3cce615au,
    0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau, 0x3cce615au, 0xbc8c5648u,
    0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu,
    0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u,
    0xba87ac28u, 0x3d299511u, 0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u,
    0x3d299511u, 0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u,
    0x3d284faau, 0x3cce615au, 0xbc8c5648u, 0xbd45c51cu, 0xbd28e7c7u, 0xba87ac28u, 0x3d299511u, 0x3d284faau,
    0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu,
    0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du,
    0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du, 0x3c7e197du,
    0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu,
    0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u,
    0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u,
    0xbaf1bb07u, 0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u,
    0x3d53f41fu, 0x3d25869du, 0x3c7e197du, 0xbcaea4eeu, 0xbd372f65u, 0xbd22f167u, 0xbaf1bb07u, 0x3d53f41fu
};

static const uint32_t expected_ckv_new[B * DCKV] = {
    0xbf8822bdu, 0x3f74c84fu, 0x3f8971d8u, 0x3fd3672du, 0xbdd17085u, 0xbf96192cu, 0xbf7c333au, 0xbf992715u,
    0x3f88ca4au, 0x3f98b761u, 0x3fb2060bu, 0xbdb2060bu, 0xbfa8dc52u, 0xbf8cef73u, 0xbfaa2b6cu, 0x3f66622cu,
    0x3f8c0484u, 0x3f2e2b15u, 0x3fd72629u, 0xbf09e21bu, 0xbfaf05a5u, 0xbfae2b15u, 0xbeae2b15u, 0x3f9d8515u,
    0x3f42a89fu, 0x3fef0df5u, 0xbee83971u, 0xbf94c4cdu, 0xbfc3f078u, 0xbec2a89fu, 0x3faf05a5u, 0x3f23ec50u,
    0x3f6669a2u, 0x3fa69bf0u, 0xbe6669a2u, 0xbfc1cf85u, 0xbfb40286u, 0xbf20023fu, 0x3f959bb3u, 0x3f819b6bu,
    0x3fba35d0u, 0xbe8001ccu, 0xbfa3357du, 0xbf990226u, 0xbf340286u, 0x3fa7358cu, 0x3f900205u, 0x3f9ccf00u,
    0x3fd4b207u, 0xbe98fa23u, 0xbf8be35du, 0xbfc62cc4u, 0xbef56af5u, 0x3f650e7eu, 0x3ed09aeau, 0x3fef4848u,
    0xbeaaf972u, 0xbf9b6e68u, 0xbfa6e255u, 0xbed09aeau, 0x3f80d827u, 0x3ee9259cu, 0x4004ef45u, 0xbe8ffa7bu
};

static const uint32_t expected_kr_new[B * DR] = {
    0x3e57f68du, 0x3e5da3a4u, 0xbeb296a9u, 0xbe82afecu, 0x3e1602c9u, 0xbe4e0f5eu, 0xbeba8badu, 0xbeb2de30u,
    0x3d56e76du, 0xbeddfcc2u, 0x3eca0da3u, 0x3e8e0972u, 0xbc845992u, 0x3e981ecau, 0x3eb9662fu, 0x3eb205ddu,
    0xbecd7a67u, 0x3eb949cbu, 0xbe921e5au, 0xbe07cca4u, 0xbdd68faau, 0xbef49423u, 0xbecc3101u, 0xbe6d9a82u,
    0x3edef326u, 0x3e08cc25u, 0x3e6b4b40u, 0xbd146b2eu, 0x3e185b15u, 0x3ed273a4u, 0x3e8b5ad5u, 0x3dcb10e3u
};

static void fill_pattern(float *values, int count, int period, int center, float scale)
{
    for (int i = 0; i < count; ++i) {
        values[i] = (float)(i % period - center) * scale;
    }
}

static float ckv_initial(int i)
{
    return (float)((i * 3 + 1) % 13 - 6) * 0.0625f;
}

static float kr_initial(int i)
{
    return (float)((i * 5 + 2) % 11 - 5) * 0.0625f;
}

static void prepare_fixture(void)
{
    fill_pattern(x, B * D, 17, 8, 0.0625f);
    fill_pattern(wdkv, D * DCKV, 7, 3, 0.03125f);
    fill_pattern(wdq, D * DCQ, 11, 5, 0.03125f);
    fill_pattern(wuk, DCKV * H * DH, 5, 2, 0.03125f);
    fill_pattern(wuv, DCKV * H * DV, 7, 3, 0.03125f);
    fill_pattern(wuq, DCQ * H * DH, 11, 5, 0.03125f);
    fill_pattern(wqr, DCQ * H * DR, 13, 6, 0.03125f);
    fill_pattern(wkr, D * DR, 9, 4, 0.03125f);
    fill_pattern(wo, H * DV * D, 7, 3, 0.03125f);

    for (int i = 0; i < DCQ; ++i) {
        q_gamma[i] = 1.f + (float)(i % 3) * 0.125f;
    }
    for (int i = 0; i < DCKV; ++i) {
        kv_gamma[i] = 1.f + (float)(i % 5) * 0.0625f;
    }
    for (int i = 0; i < B * KV_MAX * DCKV; ++i) {
        ckv_cache[i] = ckv_initial(i);
    }
    for (int i = 0; i < B * KV_MAX * DR; ++i) {
        kr_cache[i] = kr_initial(i);
    }
    for (int bi = 0; bi < B; ++bi) {
        for (int p = 0; p < DR / 2; ++p) {
            float angle = (float)(KV_LEN + bi) * powf(10000.f, -(float)(2 * p) / DR);
            cosv[bi * (DR / 2) + p] = cosf(angle);
            sinv[bi * (DR / 2) + p] = sinf(angle);
        }
    }
    for (int i = 0; i < B * D; ++i) {
        y[i] = gemmini_u32_to_f32(0x7fc00000u);
    }
}

int main(void)
{
    const mla_decode_shape shape = {
        B, KV_MAX, KV_LEN, D, DCQ, DCKV, H, DH, DR, DV,
        1e-6f, 1.f / sqrtf((float)(DH + DR))
    };
    const mla_decode_weights weights = {wdkv, wuk, wuv, wdq, wuq, wqr, wkr, wo, q_gamma, kv_gamma};
    mla_decode_kv_cache cache = {ckv_cache, kr_cache};
    mla_decode_workspace workspace = {cq, qc, q_abs, qr, o_lat, heads, scores};
    prepare_fixture();

    const uint64_t t0 = gemmini_rdcycle();
    const uint64_t i0 = gemmini_rdinstret();
    int rc = mla_decode_fp32(x, &weights, &shape, cosv, sinv, &cache, &workspace, y);
    const uint64_t i1 = gemmini_rdinstret();
    const uint64_t t1 = gemmini_rdcycle();

    /* Check all outputs and both complete cache arrays. Only slot KV_LEN
       may change. Appended values match the independent oracle within the
       original selftest tolerance; all other cache words are bit-exact. */
    const float tol = 1e-5f;
    int mismatch = rc != 0, nan_or_inf = 0;
    float max_err = 0.f;
    for (int i = 0; i < B * D; ++i) {
        mismatch += gemmini_check_f32(y[i], gemmini_u32_to_f32(expected_y[i]),
                                     tol, &max_err, &nan_or_inf);
    }
    for (int bi = 0; bi < B; ++bi) {
        for (int slot = 0; slot < KV_MAX; ++slot) {
            for (int c = 0; c < DCKV; ++c) {
                int i = (bi * KV_MAX + slot) * DCKV + c;
                if (slot == KV_LEN) {
                    mismatch += gemmini_check_f32(ckv_cache[i],
                        gemmini_u32_to_f32(expected_ckv_new[bi * DCKV + c]),
                        tol, &max_err, &nan_or_inf);
                } else {
                    mismatch += gemmini_f32_to_u32(ckv_cache[i]) != gemmini_f32_to_u32(ckv_initial(i));
                    nan_or_inf += !gemmini_is_finite_f32(ckv_cache[i]);
                }
            }
            for (int d = 0; d < DR; ++d) {
                int i = (bi * KV_MAX + slot) * DR + d;
                if (slot == KV_LEN) {
                    mismatch += gemmini_check_f32(kr_cache[i],
                        gemmini_u32_to_f32(expected_kr_new[bi * DR + d]),
                        tol, &max_err, &nan_or_inf);
                } else {
                    mismatch += gemmini_f32_to_u32(kr_cache[i]) != gemmini_f32_to_u32(kr_initial(i));
                    nan_or_inf += !gemmini_is_finite_f32(kr_cache[i]);
                }
            }
        }
    }

    return gemmini_emit_report("ah34_mla_decode", "rocket_scalar",
                               "B4/D64/H4/KV32 FP32 MLA Batch Decode",
                               "MAC", WORK_MAC, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source MLA Batch Decode; independent expanded-K/V oracle; all Y and cache slots checked");
}
