/*
 * l1_mlayer 片上驻留批量基准，沿用原 8x16x16 输入及 UINT32 参考。
 * CYCLES 覆盖 32 次矩阵乘的 RoCC 发令、片上读写及批末 fence。
 * E2E_CYCLES 另计这一个批次的打包、DMA 搬入搬出和结果回写。
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern size_t l1_mlayer(const uint32_t *a, const uint32_t *b, uint32_t *c,
                        size_t m, size_t k, size_t n);

enum { M = 8, K = 16, N = 16, REPEATS = 32 };
enum { A_SPAD = 0, B_SPAD = DIM };

#define ACC_ADDRESS (UINT32_C(1) << (ADDR_LEN - 1))
#define ACC_FULL_WIDTH (UINT32_C(1) << (ADDR_LEN - 3))

_Static_assert(DIM == 16 && ADDR_LEN == 32, "requires the 16x16 Gemmini configuration");
_Static_assert(sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "requires INT8 and INT32");
_Static_assert((REPEATS + 1) * DIM <= ACC_ROWS, "output tiles exceed the accumulator");

static uint32_t a_u32[M * K];
static uint32_t b_u32[K * N];
static uint32_t c_ref[M * N];
static uint32_t c_out[REPEATS][M][N];

static elem_t a_int8[M][K] row_align(1);
static elem_t b_int8[K][N] row_align(1);
static acc_t c_int32[REPEATS][M][N] row_align_acc(1);

static void prepare_inputs(void)
{
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < K; ++r) {
            a_int8[i][r] = (elem_t)a_u32[i * K + r];
        }
    }
    for (int r = 0; r < K; ++r) {
        for (int j = 0; j < N; ++j) {
            b_int8[r][j] = (elem_t)b_u32[r * N + j];
        }
    }

    /* 上游 RoCC 低级指令宏不保证编译器内存屏障。 */
    __asm__ __volatile__("" ::: "memory");
    gemmini_extended_mvin(a_int8, A_SPAD, K, M);
    gemmini_extended_mvin(b_int8, B_SPAD, N, K);
    gemmini_fence();
}

static void first_matmul(uint32_t output)
{
    gemmini_extended_preload(B_SPAD, output, N, K, N, M);
    gemmini_extended_compute_preloaded(A_SPAD, GARBAGE_ADDR, K, M, DIM, DIM);
}

static void restore_outputs(void)
{
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        uint32_t output = ACC_ADDRESS | ACC_FULL_WIDTH | (uint32_t)(repeat * DIM);
        gemmini_extended_mvout(c_int32[repeat], output, N, M);
    }
    gemmini_fence();
    __asm__ __volatile__("" ::: "memory");
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                c_out[repeat][i][j] = (uint32_t)c_int32[repeat][i][j];
            }
        }
    }
}

int main(void)
{
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < K; ++r) {
            a_u32[i * K + r] = (uint32_t)(i + 1 + r);
        }
    }
    for (int r = 0; r < K; ++r) {
        for (int j = 0; j < N; ++j) {
            b_u32[r * N + j] = (uint32_t)(r + 1 + j);
        }
    }
    int mismatch = l1_mlayer(a_u32, b_u32, c_ref, M, K, N) != M * N;

    gemmini_flush(0);
    gemmini_config_ld(K * sizeof(elem_t));
    gemmini_config_st(N * sizeof(acc_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);

    /* 预热使用独立的 ACC 行区间，避免掩盖任一测试结果未写入。 */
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
        /* 复用已预载的 B，每次覆盖独立 ACC tile。 */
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

    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                if (c_out[repeat][i][j] != c_ref[i * N + j]) {
                    if (mismatch < 8) {
                        printf("mismatch C[%d,%d,%d]=%u expect=%u\n",
                               repeat, i, j, (unsigned)c_out[repeat][i][j],
                               (unsigned)c_ref[i * N + j]);
                    }
                    ++mismatch;
                }
            }
        }
    }

    printf("ONCHIP_REPEATS=%d\n"
           "ONCHIP_MAC_PER_MATMUL=%d\n"
           "PHASE_PACK_AND_MVIN_CYCLES=%lu\n"
           "PHASE_ONCHIP_CYCLES=%lu\n"
           "PHASE_MVOUT_AND_RESTORE_CYCLES=%lu\n",
           REPEATS, M * K * N, (unsigned long)(onchip_start - e2e_start),
           (unsigned long)(onchip_end - onchip_start),
           (unsigned long)(e2e_end - onchip_end));
    return gemmini_emit_report("l1_mlayer_onchip", "gemmini_rocc",
                               "32 x (M=8 K=16 N=16) resident matmul", "MAC",
                               (uint64_t)REPEATS * M * K * N,
                               onchip_end - onchip_start,
                               onchip_inst_end - onchip_inst_start,
                               e2e_end - e2e_start,
                               e2e_inst_end - e2e_inst_start,
                               mismatch, 0, 0u,
                               "WS; A/B in scratchpad; B reused; 32 INT32 accumulator tiles; "
                               "CYCLES excludes DMA; E2E covers pack/mvin/batch/mvout/restore");
}
