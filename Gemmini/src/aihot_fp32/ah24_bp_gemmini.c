/*
 * ah24_bp_gemmini.c
 * 同源链接 ref_c/aihot_fp32/ah24_bp.c (-DAIHOT_NO_MAIN)，支持双轨对比：
 *   - 轨道 A (rocket_scalar)：直接调用 bp_fp32（M=8, K=16, N=8 -> dX=dY@W^T + dW=X^T@dY = 2048 MAC）；
 *   - 轨道 B (gemmini_rocc)：利用 0.125 精确二进输入无损 *8 转 int8（含转置打包），连续调用两次
 *     tiled_matmul_auto (WS, full_C=true) 后 *(1/64) 还原 dX 与 dW，全量 256 输出 0 误差对拍。
 */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void bp_fp32(const float *X, const float *W, const float *dY, float *dX, float *dW, int M, int K, int N);

enum { M = 8, K = 16, N = 8 };
static float X_fp[M * K], W_fp[K * N], dY_fp[M * N], dX_out[M * K], dW_out[K * N];
static const uint32_t dX_ref_bits[128] = {
    0x3eb00000u, 0x3d400000u, 0xbe100000u, 0xbe600000u, 0xbe400000u, 0xbd400000u, 0x3e500000u, 0x3eb00000u,
    0x3d400000u, 0xbe100000u, 0xbe600000u, 0xbe400000u, 0xbd400000u, 0x3e500000u, 0x3eb00000u, 0x3d400000u,
    0xbf0c0000u, 0xbec00000u, 0xbdc00000u, 0x3e980000u, 0x3f4c0000u, 0x3e500000u, 0xbe900000u, 0xbf0c0000u,
    0xbec00000u, 0xbdc00000u, 0x3e980000u, 0x3f4c0000u, 0x3e500000u, 0xbe900000u, 0xbf0c0000u, 0xbec00000u,
    0x3de00000u, 0x3f400000u, 0x3e980000u, 0xbd400000u, 0xbe900000u, 0xbed00000u, 0xbed80000u, 0x3de00000u,
    0x3f400000u, 0x3e980000u, 0xbd400000u, 0xbe900000u, 0xbed00000u, 0xbed80000u, 0x3de00000u, 0x3f400000u,
    0x3e800000u, 0xbc800000u, 0xbe300000u, 0xbe600000u, 0xbe200000u, 0x3c800000u, 0x3e980000u, 0x3e800000u,
    0xbc800000u, 0xbe300000u, 0xbe600000u, 0xbe200000u, 0x3c800000u, 0x3e980000u, 0x3e800000u, 0xbc800000u,
    0xbe000000u, 0xbe880000u, 0xbe980000u, 0xbe600000u, 0xbd000000u, 0x3e880000u, 0x3f2c0000u, 0xbe000000u,
    0xbe880000u, 0xbe980000u, 0xbe600000u, 0xbd000000u, 0x3e880000u, 0x3f2c0000u, 0xbe000000u, 0xbe880000u,
    0xbf000000u, 0xbe300000u, 0x3e880000u, 0x3f500000u, 0x3e880000u, 0xbe300000u, 0xbf000000u, 0xbf000000u,
    0xbe300000u, 0x3e880000u, 0x3f500000u, 0x3e880000u, 0xbe300000u, 0xbf000000u, 0xbf000000u, 0xbe300000u,
    0x3f2c0000u, 0x3e880000u, 0xbd000000u, 0xbe600000u, 0xbe980000u, 0xbe880000u, 0xbe000000u, 0x3f2c0000u,
    0x3e880000u, 0xbd000000u, 0xbe600000u, 0xbe980000u, 0xbe880000u, 0xbe000000u, 0x3f2c0000u, 0x3e880000u,
    0x3e980000u, 0x3c800000u, 0xbe200000u, 0xbe600000u, 0xbe300000u, 0xbc800000u, 0x3e800000u, 0x3e980000u,
    0x3c800000u, 0xbe200000u, 0xbe600000u, 0xbe300000u, 0xbc800000u, 0x3e800000u, 0x3e980000u, 0x3c800000u
};
static const uint32_t dW_ref_bits[128] = {
    0x3f880000u, 0x3f200000u, 0x3f860000u, 0x3dc00000u, 0xbe300000u, 0x3e800000u, 0xbf080000u, 0xbf200000u,
    0x3e600000u, 0xbf080000u, 0xbe800000u, 0x3fb40000u, 0x3f540000u, 0x3f8e0000u, 0x3c800000u, 0xbec80000u,
    0x3e300000u, 0xbf640000u, 0xbf400000u, 0x3f180000u, 0xbe980000u, 0xbe200000u, 0x3fae0000u, 0x3f240000u,
    0x3f6c0000u, 0xbee80000u, 0xbee80000u, 0x3f140000u, 0xbf200000u, 0xbf200000u, 0x3f140000u, 0xbee80000u,
    0xbee80000u, 0x3f480000u, 0x3f240000u, 0x3fae0000u, 0xbe200000u, 0xbe980000u, 0x3f180000u, 0xbf400000u,
    0xbf840000u, 0xbde00000u, 0xbec80000u, 0x3c800000u, 0x3f8e0000u, 0x3f540000u, 0x3fb40000u, 0xbe800000u,
    0xbf500000u, 0xbe500000u, 0xbf200000u, 0xbf080000u, 0x3e800000u, 0xbe300000u, 0x3dc00000u, 0x3f860000u,
    0x3e500000u, 0x3f000000u, 0xbd800000u, 0xbe900000u, 0x3e400000u, 0xbec00000u, 0xbed80000u, 0x3e600000u,
    0x3e200000u, 0x3ed00000u, 0xbd000000u, 0xbe980000u, 0x3e000000u, 0xbea00000u, 0xbed00000u, 0x3e400000u,
    0x3de00000u, 0x3ea00000u, 0x00000000u, 0xbea00000u, 0x3d800000u, 0xbe800000u, 0xbec80000u, 0x3e200000u,
    0x3d800000u, 0x3e600000u, 0x3d000000u, 0xbea80000u, 0x00000000u, 0xbe400000u, 0xbec00000u, 0x3e000000u,
    0x3c800000u, 0x3e000000u, 0x3d800000u, 0xbeb00000u, 0xbd800000u, 0xbe000000u, 0xbeb80000u, 0x3dc00000u,
    0xbd000000u, 0x3d000000u, 0x3dc00000u, 0xbeb80000u, 0xbe000000u, 0xbd800000u, 0xbeb00000u, 0x3d800000u,
    0xbda00000u, 0xbd800000u, 0x3e000000u, 0xbec00000u, 0xbe400000u, 0x00000000u, 0xbea80000u, 0x3d000000u,
    0xbe000000u, 0xbe200000u, 0x3e200000u, 0xbec80000u, 0xbe800000u, 0x3d800000u, 0xbea00000u, 0x00000000u,
    0xbe300000u, 0xbe800000u, 0x3e400000u, 0xbed00000u, 0xbea00000u, 0x3e000000u, 0xbe980000u, 0xbd000000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t dY_q[16][16] row_align(1);
static elem_t WT_q[16][16] row_align(1);
static elem_t XT_q[16][16] row_align(1);
static acc_t  dX_acc[16][16] row_align_acc(1);
static acc_t  dW_acc[16][16] row_align_acc(1);
#endif

int main(void)
{
    int i, j, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1, e2e_t0, e2e_t1, e2e_i0, e2e_i1;

    for (i = 0; i < M * K; ++i) { X_fp[i] = (float)(i % 17 - 8) * 0.125f; dX_out[i] = 0.0f; }
    for (i = 0; i < K * N; ++i) { W_fp[i] = (float)(i % 7 - 3) * 0.125f; dW_out[i] = 0.0f; }
    for (i = 0; i < M * N; ++i) dY_fp[i] = (float)(i % 11 - 5) * 0.125f;

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);

    e2e_t0 = gemmini_rdcycle(); e2e_i0 = gemmini_rdinstret();
    for (i = 0; i < 16; ++i) {
        for (j = 0; j < 16; ++j) {
            dY_q[i][j] = (i < M && j < N) ? (elem_t)(int)(dY_fp[i * N + j] * 8.0f) : (elem_t)0;
            WT_q[i][j] = (i < N && j < K) ? (elem_t)(int)(W_fp[j * N + i] * 8.0f) : (elem_t)0;
            XT_q[i][j] = (i < K && j < M) ? (elem_t)(int)(X_fp[j * K + i] * 8.0f) : (elem_t)0;
        }
    }

    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    /* dX[M,K] = dY[M,N] * W^T[N,K] */
    tiled_matmul_auto(M, K, N,
                      &dY_q[0][0], &WT_q[0][0],
                      NULL, &dX_acc[0][0],
                      16, 16, 16, 16,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    /* dW[K,N] = X^T[K,M] * dY[M,N] */
    tiled_matmul_auto(K, N, M,
                      &XT_q[0][0], &dY_q[0][0],
                      NULL, &dW_acc[0][0],
                      16, 16, 16, 16,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    gemmini_fence();
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();

    for (i = 0; i < M; ++i)
        for (j = 0; j < K; ++j)
            dX_out[i * K + j] = (float)dX_acc[i][j] * (1.0f / 64.0f);
    for (i = 0; i < K; ++i)
        for (j = 0; j < N; ++j)
            dW_out[i * N + j] = (float)dW_acc[i][j] * (1.0f / 64.0f);
    e2e_i1 = gemmini_rdinstret(); e2e_t1 = gemmini_rdcycle();

    const char *mode_name = "gemmini_rocc";
    const char *note_str = "Gemmini WS 2xGEMM (dX+dW) full_C=true exact dyadic scale=8 vs bp_fp32; E2E includes transpose+quant+compute+dequant";
#else
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    bp_fp32(X_fp, W_fp, dY_fp, dX_out, dW_out, M, K, N);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    e2e_t0 = t0; e2e_t1 = t1; e2e_i0 = i0; e2e_i1 = i1;
    const char *mode_name = "rocket_scalar";
    const char *note_str = "same-source ref_c/aihot_fp32/ah24_bp.c on Rocket RV64GC FPU";
#endif

    for (i = 0; i < M * K; ++i) {
        if (gemmini_check_f32(dX_out[i], gemmini_u32_to_f32(dX_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
    for (i = 0; i < K * N; ++i) {
        if (gemmini_check_f32(dW_out[i], gemmini_u32_to_f32(dW_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah24_bp", mode_name, "M8/K16/N8 BP dX+dW (2048 MAC)",
                               "MAC", 2 * M * K * N, t1 - t0, i1 - i0, e2e_t1 - e2e_t0, e2e_i1 - e2e_i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err), note_str);
}
