/*
 * AH15 GEMV 片上驻留批量基准，沿用原 16x16 FP32 输入和无损 x8 定标。
 * GEMV 映射为 M=16、K=16、N=1，每轮 256 个有效 MAC。
 * CYCLES 记 32 轮片上发令、执行和批末同步，E2E 另计转换与 DMA。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern void gemv_fp32(const float *a, const float *x, float *y, int m, int k);

enum { M = 16, K = 16, N = 1, REPEATS = 32 };
enum { A_SPAD = 0, X_SPAD = DIM };

#define ACC_ADDRESS (UINT32_C(1) << (ADDR_LEN - 1))
#define ACC_FULL_WIDTH (UINT32_C(1) << (ADDR_LEN - 3))

_Static_assert(DIM == 16 && ADDR_LEN == 32, "requires the 16x16 Gemmini configuration");
_Static_assert(sizeof(elem_t) == 1 && (elem_t)-1 < 0 && sizeof(acc_t) == 4,
               "requires INT8 and INT32");
_Static_assert((REPEATS + 1) * DIM <= ACC_ROWS, "output tiles exceed the accumulator");

static float a_fp[M * K];
static float x_fp[K];
static float y_ref[M];
static float y_out[REPEATS][M];

static elem_t a_int8[M][DIM] row_align(1);
static elem_t x_int8[K][DIM] row_align(1);
static acc_t y_int32[REPEATS][M][DIM] row_align_acc(1);

static void prepare_inputs(void)
{
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < K; ++r) {
            a_int8[i][r] = (elem_t)(int)(a_fp[i * K + r] * 8.0f);
        }
    }
    for (int r = 0; r < K; ++r) {
        x_int8[r][0] = (elem_t)(int)(x_fp[r] * 8.0f);
    }

    /* 两个输入具有相同的内存行距，X 仅搬入其有效列。 */
    __asm__ __volatile__("" ::: "memory");
    gemmini_extended_mvin(a_int8, A_SPAD, K, M);
    gemmini_extended_mvin(x_int8, X_SPAD, N, K);
    gemmini_fence();
}

static void first_matmul(uint32_t output)
{
    gemmini_extended_preload(X_SPAD, output, N, K, N, M);
    gemmini_extended_compute_preloaded(A_SPAD, GARBAGE_ADDR, K, M, DIM, DIM);
}

static void restore_outputs(void)
{
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        uint32_t output = ACC_ADDRESS | ACC_FULL_WIDTH | (uint32_t)(repeat * DIM);
        gemmini_extended_mvout(y_int32[repeat], output, N, M);
    }
    gemmini_fence();
    __asm__ __volatile__("" ::: "memory");
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            y_out[repeat][i] = (float)y_int32[repeat][i][0] * (1.0f / 64.0f);
        }
    }
}

int main(void)
{
    for (int i = 0; i < M * K; ++i) {
        a_fp[i] = (float)(i % 17 - 8) * 0.125f;
    }
    for (int r = 0; r < K; ++r) {
        x_fp[r] = (float)(r % 7 - 3) * 0.125f;
    }
    gemv_fp32(a_fp, x_fp, y_ref, M, K);

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(acc_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);

    /* 预热写入独立 ACC tile，测试批次的各轮结果另行取回。 */
    prepare_inputs();
    first_matmul(ACC_ADDRESS | (REPEATS * DIM));
    gemmini_fence();

    uint64_t e2e_start = gemmini_rdcycle();
    uint64_t e2e_inst_start = gemmini_rdinstret();
    prepare_inputs();

    uint64_t onchip_start = gemmini_rdcycle();
    uint64_t onchip_inst_start = gemmini_rdinstret();
    first_matmul(ACC_ADDRESS);
    for (int repeat = 1; repeat < REPEATS; ++repeat) {
        uint32_t output = ACC_ADDRESS | (uint32_t)(repeat * DIM);
        gemmini_extended_preload(GARBAGE_ADDR, output, N, K, N, M);
        gemmini_extended_compute_accumulated(A_SPAD, GARBAGE_ADDR, K, M, DIM, DIM);
    }
    gemmini_fence();
    uint64_t onchip_inst_end = gemmini_rdinstret();
    uint64_t onchip_end = gemmini_rdcycle();

    restore_outputs();
    uint64_t e2e_inst_end = gemmini_rdinstret();
    uint64_t e2e_end = gemmini_rdcycle();

    int mismatch = 0;
    int nan_or_inf = 0;
    float max_err = 0.0f;
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            if (gemmini_check_f32(y_out[repeat][i], y_ref[i], 0.0f, &max_err, &nan_or_inf)) {
                if (mismatch < 8) {
                    printf("mismatch Y[%d,%d]=0x%08x expect=0x%08x\n", repeat, i,
                           gemmini_f32_to_u32(y_out[repeat][i]), gemmini_f32_to_u32(y_ref[i]));
                }
                ++mismatch;
            }
        }
    }

    printf("ONCHIP_REPEATS=%d\n"
           "ONCHIP_MAC_PER_MATMUL=%d\n"
           "ONCHIP_LOGICAL_OUTPUT_COLUMNS=%d\n"
           "ONCHIP_REDUCTION_LANES=%d\n"
           "PHASE_PACK_AND_MVIN_CYCLES=%lu\n"
           "PHASE_ONCHIP_CYCLES=%lu\n"
           "PHASE_MVOUT_AND_RESTORE_CYCLES=%lu\n",
           REPEATS, M * K * N, N, K, (unsigned long)(onchip_start - e2e_start),
           (unsigned long)(onchip_end - onchip_start),
           (unsigned long)(e2e_end - onchip_end));
    return gemmini_emit_report("ah15_gemv_onchip", "gemmini_rocc",
                               "32 x (M=16 K=16 N=1) resident GEMV", "MAC",
                               (uint64_t)REPEATS * M * K * N,
                               onchip_end - onchip_start,
                               onchip_inst_end - onchip_inst_start,
                               e2e_end - e2e_start,
                               e2e_inst_end - e2e_inst_start,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "WS, one useful output column, X reused, "
                               "CYCLES excludes DMA, E2E includes conversion and DMA");
}
