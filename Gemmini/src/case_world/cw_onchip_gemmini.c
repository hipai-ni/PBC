/*
 * CaseWorld 片上驻留批量基准。CW10、CW11 和 CW30 各沿用正式驱动的原始输入。
 * CYCLES 覆盖 32 轮 RoCC 发令、片上执行与批末 fence。
 * 批量 E2E 另计打包、DMA 搬入搬出和输出回写。
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gemmini_bench.h"

enum { REPEATS = 32, LEFT_SPAD = 0, RIGHT_SPAD = DIM };
#define ACC_ADDRESS (UINT32_C(1) << (ADDR_LEN - 1))
#define ACC_FULL_WIDTH (UINT32_C(1) << (ADDR_LEN - 3))

static elem_t left_int8[DIM][DIM] row_align(1);
static elem_t right_int8[DIM][DIM] row_align(1);

#if CW_ONCHIP_CASE == 10
enum { M = 4, K = 5, N = 1, NNZ = 8, WORK_PER_REPEAT = NNZ };
#define CASE_ID "cw10_spmv_onchip"
#define SCALE_DESC "32 x (4x5 INT32 CSR SpMV, 8 nonzero entries)"
#define WORK_UNIT "product"

extern void SpMV(int32_t nrows, const int32_t *rowptr, const int32_t *colind,
                 const int32_t *vals, const int32_t *x, int32_t *y);

static int32_t rowptr[M + 1] = {0, 3, 5, 5, 8};
static int32_t colind[NNZ] = {4, 0, 2, 1, 3, 2, 0, 4};
static int32_t values[NNZ] = {-2, 3, 5, -4, 6, 7, -1, 2};
static int32_t dense[K * N] = {10, -3, 4, 2, -5};

static void compute_reference(int32_t *output)
{
    SpMV(M, rowptr, colind, values, dense, output);
}
#elif CW_ONCHIP_CASE == 11
enum { M = 3, K = 4, N = 3, NNZ = 5, WORK_PER_REPEAT = NNZ * N };
#define CASE_ID "cw11_spmm_onchip"
#define SCALE_DESC "32 x (3x4 * 4x3 INT32 CSR SpMM, 5 nonzero entries)"
#define WORK_UNIT "MAC"

extern void SpMM(int32_t m, int32_t n, const int32_t *rowptr, const int32_t *colind,
                 const int32_t *vals, const int32_t *b, int32_t *c);

static int32_t rowptr[M + 1] = {0, 2, 2, 5};
static int32_t colind[NNZ] = {0, 3, 1, 2, 0};
static int32_t values[NNZ] = {2, -3, 4, -1, 5};
static int32_t dense[K * N] = {1, -2, 3, 4, 5, -6, -7, 8, 9, 2, -1, 0};

static void compute_reference(int32_t *output)
{
    SpMM(M, N, rowptr, colind, values, dense, output);
}
#elif CW_ONCHIP_CASE == 30
enum { M = 16, K = 4, N = 1, WORK_PER_REPEAT = M };
#define CASE_ID "cw30_fir_lowpass_onchip"
#define SCALE_DESC "32 x (16 INT32 FIR samples, 4 taps)"
#define WORK_UNIT "sample"

extern void fir_lowpass(const int32_t *x, int32_t n, const int32_t *b, int32_t taps, int32_t *y);

static int32_t input[M] = {2, -3, 4, 1, -5, 6, 0, -2, 7, 3, -1, 8, -4, 5, 2, -6};
static int32_t coefficients[K] = {1, 2, -3, 4};

static void compute_reference(int32_t *output)
{
    fir_lowpass(input, M, coefficients, K, output);
}
#else
#error "Select CaseWorld on-chip benchmark 10, 11 or 30 with CW_ONCHIP_CASE"
#endif

_Static_assert(DIM == 16 && ADDR_LEN == 32, "requires the 16x16 Gemmini configuration");
_Static_assert(sizeof(elem_t) == sizeof(int8_t) && (elem_t)-1 < 0 &&
               sizeof(acc_t) == sizeof(int32_t) && (acc_t)-1 < 0,
               "requires signed INT8 inputs and INT32 outputs");
_Static_assert(M <= DIM && K <= DIM && N <= DIM, "fixture must fit in one tile");
_Static_assert((REPEATS + 1) * DIM <= ACC_ROWS, "output tiles exceed the accumulator");

static int32_t expected[M * N];
static int32_t output[REPEATS][M][N];
static acc_t output_dma[REPEATS][M][DIM] row_align_acc(1);

static void prepare_inputs(void)
{
#if CW_ONCHIP_CASE == 30
    __asm__ __volatile__("" : "+m"(input), "+m"(coefficients));
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            left_int8[i][k] = i >= k ? (elem_t)input[i - k] : 0;
        }
    }
    for (int k = 0; k < K; ++k) {
        right_int8[k][0] = (elem_t)coefficients[k];
    }
#else
    __asm__ __volatile__("" : "+m"(rowptr), "+m"(colind), "+m"(values), "+m"(dense));
    memset(left_int8, 0, sizeof(left_int8));
    for (int i = 0; i < M; ++i) {
        for (int p = rowptr[i]; p < rowptr[i + 1]; ++p) {
            left_int8[i][colind[p]] = (elem_t)values[p];
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            right_int8[k][j] = (elem_t)dense[k * N + j];
        }
    }
#endif

    __asm__ __volatile__("" ::: "memory");
    gemmini_extended_mvin(left_int8, LEFT_SPAD, K, M);
    gemmini_extended_mvin(right_int8, RIGHT_SPAD, N, K);
    gemmini_fence();
}

static void first_matmul(uint32_t output_address)
{
    gemmini_extended_preload(RIGHT_SPAD, output_address, N, K, N, M);
    gemmini_extended_compute_preloaded(LEFT_SPAD, GARBAGE_ADDR, K, M, DIM, DIM);
}

static void restore_outputs(void)
{
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        uint32_t address = ACC_ADDRESS | ACC_FULL_WIDTH | (uint32_t)(repeat * DIM);
        gemmini_extended_mvout(output_dma[repeat], address, N, M);
    }
    gemmini_fence();
    __asm__ __volatile__("" ::: "memory");
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                output[repeat][i][j] = output_dma[repeat][i][j];
            }
        }
    }
}

int main(void)
{
    compute_reference(expected);
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                output_dma[repeat][i][j] = INT32_MIN;
            }
        }
    }

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(acc_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);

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
        uint32_t address = ACC_ADDRESS | (uint32_t)(repeat * DIM);
        gemmini_extended_preload(GARBAGE_ADDR, address, N, K, N, M);
        gemmini_extended_compute_accumulated(LEFT_SPAD, GARBAGE_ADDR, K, M, DIM, DIM);
    }
    gemmini_fence();
    uint64_t onchip_inst_end = gemmini_rdinstret();
    uint64_t onchip_end = gemmini_rdcycle();

    restore_outputs();
    uint64_t e2e_inst_end = gemmini_rdinstret();
    uint64_t e2e_end = gemmini_rdcycle();

    int mismatch = 0;
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                if (output[repeat][i][j] != expected[i * N + j]) {
                    if (mismatch < 8) {
                        printf("mismatch [%d,%d,%d]=%d expect=%d\n", repeat, i, j,
                               (int)output[repeat][i][j], (int)expected[i * N + j]);
                    }
                    ++mismatch;
                }
            }
        }
    }

    printf("ONCHIP_REPEATS=%d\n"
           "ONCHIP_WORK_PER_REPEAT=%d\n"
           "ONCHIP_DENSE_MAC_PER_REPEAT=%d\n"
           "ONCHIP_M=%d\nONCHIP_K=%d\nONCHIP_N=%d\n"
           "PHASE_PACK_AND_MVIN_CYCLES=%lu\n"
           "PHASE_ONCHIP_CYCLES=%lu\n"
           "PHASE_MVOUT_AND_RESTORE_CYCLES=%lu\n",
           REPEATS, WORK_PER_REPEAT, M * K * N, M, K, N,
           (unsigned long)(onchip_start - e2e_start),
           (unsigned long)(onchip_end - onchip_start),
           (unsigned long)(e2e_end - onchip_end));
    return gemmini_emit_report(CASE_ID, "gemmini_rocc", SCALE_DESC, WORK_UNIT,
                               (uint64_t)REPEATS * WORK_PER_REPEAT,
                               onchip_end - onchip_start,
                               onchip_inst_end - onchip_inst_start,
                               e2e_end - e2e_start,
                               e2e_inst_end - e2e_inst_start,
                               mismatch, 0, 0u,
                               "WS dense tile, right operand reused, units follow the original case, "
                               "CYCLES excludes DMA, batched E2E includes packing and DMA");
}
