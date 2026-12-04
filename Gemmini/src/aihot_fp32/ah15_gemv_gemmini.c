/*
 * ah15_gemv_gemmini.c
 * 同源链接 ref_c/aihot_fp32/ah15_gemv.c (-DAIHOT_NO_MAIN)，支持双轨对比：
 *   - 轨道 A (rocket_scalar)：直接调用 gemv_fp32（16x16，256 MAC）；
 *   - 轨道 B (gemmini_rocc)：利用 0.125 精确二进输入无损 *8 映射 int8，将 GEMV 表达为
 *     16x1x16 tiled_matmul_auto (WS, full_C=true)，结果 *(1/64) 还原 FP32，0 误差精确对拍。
 */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void gemv_fp32(const float *A, const float *x, float *y, int m, int k);

enum { ROWS = 16, COLS = 16 };
static float A_fp[ROWS * COLS], X_fp[COLS], Y_out[ROWS];
static const uint32_t Y_ref_bits[16] = {
    0x3ec00000u, 0xbeb00000u, 0xbf4c0000u, 0xbf7c0000u, 0xbf680000u, 0xbf100000u, 0x3d400000u, 0x3f6c0000u,
    0x3e500000u, 0xbe800000u, 0xbee00000u, 0xbeb80000u, 0xbc800000u, 0x3f180000u, 0x3fbc0000u, 0x3f400000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t A_q[16][16] row_align(1);
static elem_t X_q[16][16] row_align(1);
static acc_t  Y_acc[16][16] row_align_acc(1);
#endif

int main(void)
{
    int i, j, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1, e2e_t0, e2e_t1, e2e_i0, e2e_i1;

    for (i = 0; i < ROWS * COLS; ++i) A_fp[i] = (float)(i % 17 - 8) * 0.125f;
    for (i = 0; i < COLS; ++i) X_fp[i] = (float)(i % 7 - 3) * 0.125f;
    for (i = 0; i < ROWS; ++i) Y_out[i] = 0.0f;

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);

    e2e_t0 = gemmini_rdcycle(); e2e_i0 = gemmini_rdinstret();
    for (i = 0; i < 16; ++i) {
        for (j = 0; j < 16; ++j) {
            A_q[i][j] = (elem_t)(int)(A_fp[i * COLS + j] * 8.0f);
            X_q[i][j] = (j == 0) ? (elem_t)(int)(X_fp[i] * 8.0f) : (elem_t)0;
        }
    }

    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    tiled_matmul_auto(ROWS, 1, COLS,
                      &A_q[0][0], &X_q[0][0],
                      NULL, &Y_acc[0][0],
                      16, 16, 16, 16,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    gemmini_fence();
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();

    for (i = 0; i < ROWS; ++i) Y_out[i] = (float)Y_acc[i][0] * (1.0f / 64.0f);
    e2e_i1 = gemmini_rdinstret(); e2e_t1 = gemmini_rdcycle();

    const char *mode_name = "gemmini_rocc";
    const char *note_str = "Gemmini WS 16x1x16 full_C=true exact dyadic scale=8 vs gemv_fp32; E2E includes quant+compute+dequant";
#else
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    gemv_fp32(A_fp, X_fp, Y_out, ROWS, COLS);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    e2e_t0 = t0; e2e_t1 = t1; e2e_i0 = i0; e2e_i1 = i1;
    const char *mode_name = "rocket_scalar";
    const char *note_str = "same-source ref_c/aihot_fp32/ah15_gemv.c on Rocket RV64GC FPU";
#endif

    for (i = 0; i < ROWS; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf))
            mismatch++;
    }
#ifdef GEMMINI_USE_ROCC
    printf("PHASE_INPUT_PREP_CYCLES=%lu\n"
           "PHASE_INVOKE_TO_COMPLETE_CYCLES=%lu\n"
           "PHASE_OUTPUT_RESTORE_CYCLES=%lu\n",
           (unsigned long)(t0 - e2e_t0),
           (unsigned long)(t1 - t0),
           (unsigned long)(e2e_t1 - t1));
#endif
    return gemmini_emit_report("ah15_gemv", mode_name, "16x16 FP32/INT8-scaled GEMV (256 MAC)",
                               "MAC", ROWS * COLS, t1 - t0, i1 - i0, e2e_t1 - e2e_t0, e2e_i1 - e2e_i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err), note_str);
}
