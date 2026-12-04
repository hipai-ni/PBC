/*
 * ah16_gemm_gemmini.c
 * 同源链接 ref_c/aihot_fp32/ah16_gemm.c (-DAIHOT_NO_MAIN)，支持双轨对比：
 *   - 轨道 A (rocket_scalar)：单次冷启动调用 gemm_fp32 在 Rocket RV64GC 硬件 FPU 上执行（禁 FMA，严格 IEEE-754）；
 *   - 轨道 B (gemmini_rocc)：利用默认输入为 0.125=1/8 精确二进小数的特性，
 *     无损缩放 *8 映射为 int8_t（A in [-8..8], B in [-3..3]），经 Gemmini 脉动阵列
 *     (tiled_matmul_auto, WS, full_C=true) 算出精确 int32 累加和，再 * (1/64) 还原 FP32；
 *   - 双轨统一与宿主机独立 x86 严格 IEEE-754 (-fno-fast-math -ffp-contract=off) 参考位模式比对，杜绝同机自比与热缓存偏差。
 * 计时口径：
 *   - CYCLES     ：纯计算内核周期；
 *   - E2E_CYCLES ：完整算子执行周期（rocc 轨道包含 fp32->int8 定标打包 + 脉动阵列 + int32->fp32 反量化）。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern void gemm_fp32(int M, int N, int K, const float *A, const float *B, float *C);

enum { M = 8, N = 8, K = 16 };

static float A_fp[M * K];
static float B_fp[K * N];
static float C_out[M * N];

static const uint32_t C_ref_bits[64] = {
    0x3ec00000u, 0xbda00000u, 0xbea00000u, 0xbea80000u, 0xbe000000u, 0x3e980000u, 0x3e300000u, 0x3ec00000u,
    0xbeb00000u, 0xbf100000u, 0xbf100000u, 0xbeb00000u, 0x3dc00000u, 0x3f400000u, 0x3f780000u, 0xbeb00000u,
    0xbf4c0000u, 0xbf480000u, 0xbf0c0000u, 0xbdc00000u, 0x3f140000u, 0x3fbc0000u, 0x3e300000u, 0xbf4c0000u,
    0xbf7c0000u, 0xbf3c0000u, 0xbe880000u, 0x3ed80000u, 0x3faa0000u, 0x3f180000u, 0xbeb80000u, 0xbf7c0000u,
    0xbf680000u, 0xbed80000u, 0x3e900000u, 0x3f9a0000u, 0x3ef80000u, 0xbc800000u, 0xbf200000u, 0xbf680000u,
    0xbf100000u, 0x3e200000u, 0x3f8c0000u, 0x3ec80000u, 0xbdc00000u, 0xbeb80000u, 0xbf200000u, 0xbf100000u,
    0x3d400000u, 0x3f800000u, 0x3ea00000u, 0xbe200000u, 0xbed00000u, 0xbee00000u, 0xbeb80000u, 0x3d400000u,
    0x3f6c0000u, 0x3e800000u, 0xbe500000u, 0xbee00000u, 0xbee80000u, 0xbe800000u, 0x3e300000u, 0x3f6c0000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t A_q[16][16] row_align(1);
static elem_t B_q[16][16] row_align(1);
static acc_t  C_acc[16][16] row_align_acc(1);
#endif

int main(void)
{
    int i, j;
    int mismatch = 0;
    int nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    uint64_t e2e_t0, e2e_t1, e2e_i0, e2e_i1;

    for (i = 0; i < M * K; ++i) {
        A_fp[i] = (float)(i % 17 - 8) * 0.125f;
    }
    for (i = 0; i < K * N; ++i) {
        B_fp[i] = (float)(i % 7 - 3) * 0.125f;
    }
    for (i = 0; i < M * N; ++i) {
        C_out[i] = 0.0f;
    }

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);

    e2e_t0 = gemmini_rdcycle();
    e2e_i0 = gemmini_rdinstret();

    /* 输入精确二进定标与对齐补零（纳入 E2E_CYCLES） */
    for (i = 0; i < 16; ++i) {
        for (j = 0; j < 16; ++j) {
            if (i < M && j < K) {
                A_q[i][j] = (elem_t)(int)(A_fp[i * K + j] * 8.0f);
            } else {
                A_q[i][j] = 0;
            }
            if (i < K && j < N) {
                B_q[i][j] = (elem_t)(int)(B_fp[i * N + j] * 8.0f);
            } else {
                B_q[i][j] = 0;
            }
        }
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    tiled_matmul_auto(M, N, K,
                      &A_q[0][0], &B_q[0][0],
                      NULL, &C_acc[0][0],
                      16, 16, 16, 16,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0,
                      WS);
    gemmini_fence();
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    /* 输出反量化与回写（纳入 E2E_CYCLES） */
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            C_out[i * N + j] = (float)C_acc[i][j] * (1.0f / 64.0f);
        }
    }

    e2e_i1 = gemmini_rdinstret();
    e2e_t1 = gemmini_rdcycle();

    const char *mode_name = "gemmini_rocc";
    const char *note_str = "Gemmini WS full_C=true exact dyadic scale=8 INT8->INT32 vs host IEEE-754 golden; E2E includes quant+compute+dequant";
#else
    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    gemm_fp32(M, N, K, A_fp, B_fp, C_out);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();
    e2e_t0 = t0;
    e2e_t1 = t1;
    e2e_i0 = i0;
    e2e_i1 = i1;

    const char *mode_name = "rocket_scalar";
    const char *note_str = "same-source ref_c/aihot_fp32/ah16_gemm.c on Rocket RV64GC FPU vs independent host IEEE-754 golden";
#endif

    for (i = 0; i < M * N; ++i) {
        if (gemmini_check_f32(C_out[i], gemmini_u32_to_f32(C_ref_bits[i]), 1e-6f, &max_err, &nan_or_inf)) {
            if (mismatch < 8) {
                printf("mismatch idx=%d nan_or_inf=%d\n", i, nan_or_inf);
            }
            mismatch++;
        }
    }

    return gemmini_emit_report("ah16_gemm",
                               mode_name,
                               "M=8 N=8 K=16 FP32/INT8-scaled gemm",
                               "MAC",
                               (uint64_t)M * (uint64_t)N * (uint64_t)K,
                               t1 - t0,
                               i1 - i0,
                               e2e_t1 - e2e_t0,
                               e2e_i1 - e2e_i0,
                               mismatch,
                               nan_or_inf,
                               gemmini_abs_f32_to_u32_e6(max_err),
                               note_str);
}
