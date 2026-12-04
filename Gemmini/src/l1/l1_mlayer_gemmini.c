/*
 * l1_mlayer_gemmini.c
 * 同源链接 ref_c/l1/l1_mlayer.c (-DL1_REFERENCE_ONLY)，支持双轨对比：
 *   - 轨道 A (rocket_scalar)：直接调用原 clean C l1_mlayer 在 Rocket 核上执行；
 *   - 轨道 B (gemmini_rocc)：使用 Gemmini 16x16 脉动阵列 (tiled_matmul_auto, WS, full_C=true)
 *     输出全宽 32 位累加结果，与原 l1_mlayer 闭式/同源参考逐元素 0 误差比对。
 * 计时口径：
 *   - CYCLES     ：标量函数调用周期，或 RoCC 调用至 gemmini_fence 完成的周期。
 *   - E2E_CYCLES ：完整算子执行周期（rocc 轨道额外包含 uint32->int8 打包补零与 int32 解包回写；
 *                  gemmini_flush(0) 为一次性硬件初始化，位于调用前）。
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern size_t l1_mlayer(const uint32_t *A, const uint32_t *B, uint32_t *C,
                        size_t m, size_t k, size_t n);

enum { M = 8, K = 16, N = 16 };

static uint32_t A_u32[M * K];
static uint32_t B_u32[K * N];
static uint32_t C_ref[M * N];
static uint32_t C_out[M * N];

#ifdef GEMMINI_USE_ROCC
/* 按 DIM=16 行对齐并零填充至 16x16，避免非 16 倍数行长时的 DMA 越界风险 */
static elem_t A_q[16][16] row_align(1);
static elem_t B_q[16][16] row_align(1);
static acc_t  C_acc[16][16] row_align_acc(1);
#endif

int main(void)
{
    int i, j, r;
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;
    uint64_t e2e_t0, e2e_t1, e2e_i0, e2e_i1;

    for (i = 0; i < M; ++i) {
        for (r = 0; r < K; ++r) {
            A_u32[i * K + r] = (uint32_t)(i + 1 + r);
        }
    }
    for (r = 0; r < K; ++r) {
        for (j = 0; j < N; ++j) {
            B_u32[r * N + j] = (uint32_t)(r + 1 + j);
        }
    }

    /* 直接使用独立数学闭式解作为参考 C_ref，避免标量轨在计时前重复调用 l1_mlayer 引入热缓存偏差 */
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            C_ref[i * N + j] = (uint32_t)(16 * (i + 1) * (j + 1) + 120 * (i + j + 2) + 1240);
        }
    }

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);

    e2e_t0 = gemmini_rdcycle();
    e2e_i0 = gemmini_rdinstret();

    /* 输入打包与对齐补零（纳入 E2E_CYCLES） */
    for (i = 0; i < 16; ++i) {
        for (j = 0; j < 16; ++j) {
            A_q[i][j] = (i < M && j < K) ? (elem_t)A_u32[i * K + j] : (elem_t)0;
            B_q[i][j] = (i < K && j < N) ? (elem_t)B_u32[i * N + j] : (elem_t)0;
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

    /* 输出解包回写至逻辑矩阵布局（纳入 E2E_CYCLES） */
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            C_out[i * N + j] = (uint32_t)C_acc[i][j];
        }
    }

    e2e_i1 = gemmini_rdinstret();
    e2e_t1 = gemmini_rdcycle();

    const char *mode_name = "gemmini_rocc";
    const char *note_str = "Gemmini WS full_C=true INT8->INT32 lossless exact match; E2E includes pack+compute+unpack";
#else
    for (i = 0; i < M * N; ++i) {
        C_out[i] = 0;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    size_t dut_cnt = l1_mlayer(A_u32, B_u32, C_out, M, K, N);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();
    e2e_t0 = t0;
    e2e_t1 = t1;
    e2e_i0 = i0;
    e2e_i1 = i1;

    if (dut_cnt != (size_t)(M * N)) {
        mismatch++;
    }
    const char *mode_name = "rocket_scalar";
    const char *note_str = "same-source ref_c/l1/l1_mlayer.c on Rocket RV64GC";
#endif

    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            if (C_out[i * N + j] != C_ref[i * N + j]) {
                if (mismatch < 8) {
                    printf("mismatch C[%d,%d]=%u expect=%u\n",
                           i, j, (unsigned)C_out[i * N + j], (unsigned)C_ref[i * N + j]);
                }
                mismatch++;
            }
        }
    }

#ifdef GEMMINI_USE_ROCC
    printf("PHASE_INPUT_PREP_CYCLES=%lu\n"
           "PHASE_INVOKE_TO_COMPLETE_CYCLES=%lu\n"
           "PHASE_OUTPUT_RESTORE_CYCLES=%lu\n",
           (unsigned long)(t0 - e2e_t0),
           (unsigned long)(t1 - t0),
           (unsigned long)(e2e_t1 - t1));
#endif
    return gemmini_emit_report("l1_mlayer",
                               mode_name,
                               "M=8 K=16 N=16 matmul",
                               "MAC",
                               (uint64_t)M * (uint64_t)K * (uint64_t)N,
                               t1 - t0,
                               i1 - i0,
                               e2e_t1 - e2e_t0,
                               e2e_i1 - e2e_i0,
                               mismatch,
                               0,
                               0u,
                               note_str);
}
