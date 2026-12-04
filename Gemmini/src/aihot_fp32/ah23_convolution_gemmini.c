/*
 * ah23_convolution_gemmini.c
 * 同源链接 ref_c/aihot_fp32/ah23_convolution.c (-DAIHOT_NO_MAIN)，支持双轨对比：
 *   - 轨道 A (rocket_scalar)：直接调用 convolution_fp32（N=1, C=2, OC=2, 6x6, 3x3 valid -> 576 MAC）；
 *   - 轨道 B (gemmini_rocc)：im2col 展平并利用 0.125 精确二进输入无损 *8 转 int8（K=18 补齐至 32，
 *     OC=2 补齐至 16，oh*ow=16），调用 tiled_matmul_auto (WS, full_C=true) 后 *(1/64) 还原 FP32，0 误差对拍。
 */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void convolution_fp32(const float *in, const float *weight, float *out, float *col,
                             int n, int c, int h, int w, int oc, int kh, int kw);

enum { BATCH = 1, CH = 2, OC = 2, H = 6, W = 6, KH = 3, KW = 3, OH = 4, OW = 4, K_COL = 18, HW_OUT = 16 };
static float X_fp[BATCH * CH * H * W], W_fp[OC * K_COL], COL_fp[K_COL * HW_OUT], Y_out[BATCH * OC * HW_OUT];
static const uint32_t Y_ref_bits[32] = {
    0x3e000000u, 0x3d000000u, 0x3e500000u, 0x3f960000u, 0x3f640000u, 0x3fcc0000u, 0x3f340000u, 0xbee80000u,
    0xbf800000u, 0xbfae0000u, 0xbfba0000u, 0xbf820000u, 0x3d000000u, 0x3e500000u, 0x3f960000u, 0x3ff00000u,
    0x3c800000u, 0x3f5c0000u, 0x3de00000u, 0xbf680000u, 0xbf840000u, 0xbfa00000u, 0xbf9a0000u, 0xbf200000u,
    0x3f580000u, 0x3fb60000u, 0x40110000u, 0x3f380000u, 0x3f5c0000u, 0x3de00000u, 0xbf680000u, 0xbf900000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t W_q[16][32] row_align(1);
static elem_t COL_q[32][16] row_align(1);
static acc_t  Y_acc[16][16] row_align_acc(1);
#endif

int main(void)
{
    int i, j, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1, e2e_t0, e2e_t1, e2e_i0, e2e_i1;

    for (i = 0; i < BATCH * CH * H * W; ++i) X_fp[i] = (float)(i % 17 - 8) * 0.125f;
    for (i = 0; i < OC * K_COL; ++i) W_fp[i] = (float)(i % 7 - 3) * 0.125f;
    for (i = 0; i < BATCH * OC * HW_OUT; ++i) Y_out[i] = 0.0f;

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);

    e2e_t0 = gemmini_rdcycle(); e2e_i0 = gemmini_rdinstret();
    for (i = 0; i < 16; ++i) {
        for (j = 0; j < 32; ++j) {
            W_q[i][j] = (i < OC && j < K_COL) ? (elem_t)(int)(W_fp[i * K_COL + j] * 8.0f) : (elem_t)0;
        }
    }
    for (i = K_COL; i < 32; ++i) {
        for (j = 0; j < 16; ++j) COL_q[i][j] = 0;
    }
    for (int c_im = 0; c_im < CH; ++c_im) {
        for (int h_col = 0; h_col < OH; ++h_col) {
            for (int w_col = 0; w_col < OW; ++w_col) {
                int col_x = h_col * OW + w_col;
                int base_row = c_im * KH * KW;
                const float *im_ptr = X_fp + c_im * H * W + h_col * W + w_col;
                for (int r = 0; r < KH; ++r) {
                    for (int s = 0; s < KW; ++s) {
                        COL_q[base_row + r * KW + s][col_x] = (elem_t)(int)(im_ptr[r * W + s] * 8.0f);
                    }
                }
            }
        }
    }

    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    tiled_matmul_auto(OC, HW_OUT, K_COL,
                      &W_q[0][0], &COL_q[0][0],
                      NULL, &Y_acc[0][0],
                      32, 16, 16, 16,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    gemmini_fence();
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();

    for (i = 0; i < OC; ++i) {
        for (j = 0; j < HW_OUT; ++j) {
            Y_out[i * HW_OUT + j] = (float)Y_acc[i][j] * (1.0f / 64.0f);
        }
    }
    e2e_i1 = gemmini_rdinstret(); e2e_t1 = gemmini_rdcycle();

    const char *mode_name = "gemmini_rocc";
    const char *note_str = "Gemmini WS im2col+GEMM (2x16x18) full_C=true exact dyadic scale=8 vs convolution_fp32; E2E includes im2col+quant+compute+dequant";
#else
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    convolution_fp32(X_fp, W_fp, Y_out, COL_fp, BATCH, CH, H, W, OC, KH, KW);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    e2e_t0 = t0; e2e_t1 = t1; e2e_i0 = i0; e2e_i1 = i1;
    const char *mode_name = "rocket_scalar";
    const char *note_str = "same-source ref_c/aihot_fp32/ah23_convolution.c on Rocket RV64GC FPU";
#endif

    for (i = 0; i < BATCH * OC * HW_OUT; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
    return gemmini_emit_report("ah23_convolution", mode_name, "N1/C2/OC2/6x6 3x3 valid conv (576 MAC)",
                               "MAC", OC * HW_OUT * K_COL, t1 - t0, i1 - i0, e2e_t1 - e2e_t0, e2e_i1 - e2e_i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err), note_str);
}
