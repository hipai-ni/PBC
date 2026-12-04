/* 同源链接 ref_c/aihot_fp32/ah33_mha_decode.c (-DAIHOT_NO_MAIN)
 * 全量校验输出 Y (32)、追加写入的 K/V cache 槽 kv_len=7 (各 32) 与其余未写缓存槽 (各 992 保持初始值)。
 */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void mha_decode_fp32(const float *x, const float *wq, const float *wk,
                            const float *wv, const float *wo, float *k_cache,
                            float *v_cache, float *y, int d_model, int num_heads,
                            int kv_max, int kv_len, float score_scale);

enum { D_MODEL = 32, HEADS = 2, KV_MAX = 32, KV_LEN = 7, HEAD_DIM = 16, WORK_PROD = 4608 };
static float X_fp[D_MODEL], Y_out[D_MODEL];
static float WQ_fp[D_MODEL * D_MODEL], WK_fp[D_MODEL * D_MODEL], WV_fp[D_MODEL * D_MODEL], WO_fp[D_MODEL * D_MODEL];
static float KC_fp[HEADS * KV_MAX * HEAD_DIM], VC_fp[HEADS * KV_MAX * HEAD_DIM];
static const uint32_t Y_ref_bits[32] = {
    0xbc92feb5u, 0x3c82dc8fu, 0x3cdf068eu, 0xbaffc304u, 0xbcbee835u, 0xbc92feb5u, 0x3c82dc8fu, 0x3cdf068eu,
    0xbaffc304u, 0xbcbee835u, 0xbc92feb5u, 0x3c82dc8fu, 0x3cdf068eu, 0xbaffc304u, 0xbcbee835u, 0xbc92feb5u,
    0x3c82dc8fu, 0x3cdf068eu, 0xbaffc304u, 0xbcbee835u, 0xbc92feb5u, 0x3c82dc8fu, 0x3cdf068eu, 0xbaffc304u,
    0xbcbee835u, 0xbc92feb5u, 0x3c82dc8fu, 0x3cdf068eu, 0xbaffc304u, 0xbcbee835u, 0xbc92feb5u, 0x3c82dc8fu
};
static const uint32_t KC_slot7_ref_bits[32] = {
    0x3d300000u, 0x3e3a0000u, 0x3e830000u, 0x3e880000u, 0x3e580000u, 0x3dbc0000u, 0xbdbc0000u, 0xbeae0000u,
    0xbe7a0000u, 0xbe5a0000u, 0xbe240000u, 0x3d300000u, 0x3e3a0000u, 0x3e830000u, 0x3e880000u, 0x3e580000u,
    0x3dbc0000u, 0xbdbc0000u, 0xbeae0000u, 0xbe7a0000u, 0xbe5a0000u, 0xbe240000u, 0x3d300000u, 0x3e3a0000u,
    0x3e830000u, 0x3e880000u, 0x3e580000u, 0x3dbc0000u, 0xbdbc0000u, 0xbeae0000u, 0xbe7a0000u, 0xbe5a0000u
};
static const uint32_t VC_slot7_ref_bits[32] = {
    0x3d580000u, 0x3b000000u, 0xbe4e0000u, 0x3ce00000u, 0x3e1e0000u, 0x3e380000u, 0x3dd40000u, 0x3e040000u,
    0x3b000000u, 0xbe8e0000u, 0xbdcc0000u, 0xbcc00000u, 0xbd480000u, 0x3d580000u, 0x3b000000u, 0xbe4e0000u,
    0x3ce00000u, 0x3e1e0000u, 0x3e380000u, 0x3dd40000u, 0x3e040000u, 0x3b000000u, 0xbe8e0000u, 0xbdcc0000u,
    0xbcc00000u, 0xbd480000u, 0x3d580000u, 0x3b000000u, 0xbe4e0000u, 0x3ce00000u, 0x3e1e0000u, 0x3e380000u
};

int main(void)
{
    int i, h, n, d, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < D_MODEL; ++i) { X_fp[i] = (float)(i % 19 - 9) * 0.0625f; Y_out[i] = 0.0f; }
    for (i = 0; i < D_MODEL * D_MODEL; ++i) {
        WQ_fp[i] = (float)(i % 7 - 3) * 0.03125f;
        WK_fp[i] = (float)(i % 11 - 5) * 0.03125f;
        WV_fp[i] = (float)(i % 13 - 6) * 0.03125f;
        WO_fp[i] = (float)(i % 5 - 2) * 0.03125f;
    }
    for (i = 0; i < HEADS * KV_MAX * HEAD_DIM; ++i) {
        KC_fp[i] = (float)(i % 17 - 8) * 0.0625f;
        VC_fp[i] = (float)(i % 23 - 11) * 0.0625f;
    }

    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    mha_decode_fp32(X_fp, WQ_fp, WK_fp, WV_fp, WO_fp, KC_fp, VC_fp, Y_out,
                    D_MODEL, HEADS, KV_MAX, KV_LEN, 0.25f);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();

    /* 1. 校验 Y 输出 */
    for (i = 0; i < D_MODEL; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
    /* 2. 校验 K/V cache：槽 kv_len=7 比对真值，其余槽保持初始值不变 */
    int s7_idx = 0;
    for (h = 0; h < HEADS; ++h) {
        for (n = 0; n < KV_MAX; ++n) {
            for (d = 0; d < HEAD_DIM; ++d) {
                int ci = (h * KV_MAX + n) * HEAD_DIM + d;
                if (n == KV_LEN) {
                    if (gemmini_check_f32(KC_fp[ci], gemmini_u32_to_f32(KC_slot7_ref_bits[s7_idx]), 1e-5f, &max_err, &nan_or_inf))
                        mismatch++;
                    if (gemmini_check_f32(VC_fp[ci], gemmini_u32_to_f32(VC_slot7_ref_bits[s7_idx]), 1e-5f, &max_err, &nan_or_inf))
                        mismatch++;
                    s7_idx++;
                } else {
                    float k_init = (float)(ci % 17 - 8) * 0.0625f;
                    float v_init = (float)(ci % 23 - 11) * 0.0625f;
                    if (gemmini_f32_to_u32(KC_fp[ci]) != gemmini_f32_to_u32(k_init)) mismatch++;
                    if (gemmini_f32_to_u32(VC_fp[ci]) != gemmini_f32_to_u32(v_init)) mismatch++;
                }
            }
        }
    }

    return gemmini_emit_report("ah33_mha_decode", "rocket_scalar", "D32/H2/KV8 FP32 MHA Decode (4608 product)",
                               "product", WORK_PROD, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source ah33_mha_decode.c on Rocket RV64GC FPU (verified Y + K_cache + V_cache)");
}
