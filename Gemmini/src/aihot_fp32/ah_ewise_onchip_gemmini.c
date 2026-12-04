/*
 * Small original AH01/AH02/AH05 fixtures in a resident WS batch. A and the
 * all-ones weight column are in scratchpad before the timed interval.
 * Result tiles stay in the INT32 accumulator until after the batch fence.
 */
#include <stdint.h>
#include "gemmini_bench.h"

#ifndef ONCHIP_SCALING
#define ONCHIP_SCALING 0
#endif

enum { REPEATS = 15 };
#if ONCHIP_REDUCE
enum { ROWS = 32, TILE_K = 16, K_TILES = 2, WORK_PER_FIXTURE = 1024 };
#define CASE_ID "ah05_reduce_onchip"
#define SCALE_DESC "15 x (32x32 FP32 row sum) resident batch"
extern void reduce_fp32(const float *in, float *out, int rows, int cols);
#elif ONCHIP_SCALING
enum { ROWS = 64, TILE_K = 1, K_TILES = 1, WORK_PER_FIXTURE = 64 };
#define CASE_ID "ah02_scaling_onchip"
#define SCALE_DESC "15 x (N=64 FP32 scaling) resident batch"
extern void scaling_fp32(const float *in, float *out, int n, float scale);
#else
enum { ROWS = 64, TILE_K = 2, K_TILES = 1, WORK_PER_FIXTURE = 64 };
#define CASE_ID "ah01_ew_add_onchip"
#define SCALE_DESC "15 x (N=64 FP32 elementwise add) resident batch"
extern void ew_add_fp32(const float *a, const float *b, float *y, int n);
#endif

enum { M_TILES = ROWS / DIM, WEIGHTS_SPAD = M_TILES * K_TILES * DIM };
#define ACC_ADDRESS (UINT32_C(1) << (ADDR_LEN - 1))
#define ACC_ADD (UINT32_C(1) << (ADDR_LEN - 2))
#define ACC_FULL_WIDTH (UINT32_C(1) << (ADDR_LEN - 3))

_Static_assert(DIM == 16 && ADDR_LEN == 32, "requires 16x16 Gemmini");
_Static_assert(sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "requires INT8 and INT32");
_Static_assert(REPEATS * ROWS + DIM <= ACC_ROWS, "output and warmup must fit ACC");

static elem_t input_tiles[M_TILES][K_TILES][DIM][DIM] row_align(1);
static elem_t weights[DIM][DIM] row_align(1);
static acc_t output[REPEATS][ROWS][DIM] row_align_acc(1);
static float result[REPEATS][ROWS], reference[ROWS];

#if ONCHIP_REDUCE
static float input[ROWS][K_TILES * TILE_K];
#elif ONCHIP_SCALING
static float input[ROWS];
static const float coefficient = 0.5f;
#else
static float input_a[ROWS], input_b[ROWS];
#endif

static void make_fixture(void)
{
#if ONCHIP_REDUCE
    for (int row = 0; row < ROWS; ++row) {
        for (int col = 0; col < K_TILES * TILE_K; ++col) {
            const int idx = row * (K_TILES * TILE_K) + col;
            input[row][col] = (float)(idx % 17 - 8) * 0.125f;
        }
    }
    reduce_fp32(&input[0][0], reference, ROWS, K_TILES * TILE_K);
#elif ONCHIP_SCALING
    for (int i = 0; i < ROWS; ++i) {
        input[i] = (float)(i % 17 - 8) * 0.25f;
    }
    scaling_fp32(input, reference, ROWS, coefficient);
#else
    for (int i = 0; i < ROWS; ++i) {
        input_a[i] = (float)(i % 17 - 8) * 0.25f;
        input_b[i] = (float)(i % 11 - 5) * 0.125f;
    }
    ew_add_fp32(input_a, input_b, reference, ROWS);
#endif
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int row = 0; row < ROWS; ++row) {
            output[repeat][row][0] = INT32_MIN;
        }
    }
}

static void pack_and_move_inputs(void)
{
    for (int m = 0; m < M_TILES; ++m) {
        for (int k = 0; k < K_TILES; ++k) {
            for (int row = 0; row < DIM; ++row) {
                const int index = m * DIM + row;
#if ONCHIP_REDUCE
                for (int col = 0; col < TILE_K; ++col) {
                    input_tiles[m][k][row][col] =
                        (elem_t)(input[index][k * TILE_K + col] * 8.f);
                }
#elif ONCHIP_SCALING
                input_tiles[m][k][row][0] = (elem_t)(input[index] * 4.f);
#else
                /* [a_i, b_i] times [1, 1]^T is exact after scale-8 conversion. */
                input_tiles[m][k][row][0] = (elem_t)(input_a[index] * 8.f);
                input_tiles[m][k][row][1] = (elem_t)(input_b[index] * 8.f);
#endif
            }
        }
    }
#if ONCHIP_SCALING
    weights[0][0] = (elem_t)(coefficient * 2.f);
#else
    for (int row = 0; row < TILE_K; ++row) {
        weights[row][0] = 1;
    }
#endif

    __asm__ __volatile__("" ::: "memory");
    for (int m = 0; m < M_TILES; ++m) {
        for (int k = 0; k < K_TILES; ++k) {
            const uint32_t a = (uint32_t)((m * K_TILES + k) * DIM);
            gemmini_extended_mvin(input_tiles[m][k], a, DIM, DIM);
        }
    }
    gemmini_extended_mvin(weights, WEIGHTS_SPAD, DIM, DIM);
    gemmini_fence();
}

static void compute_tile(uint32_t a, uint32_t c, int load_weights)
{
    if (load_weights) {
        gemmini_extended_preload(WEIGHTS_SPAD, c, 1, TILE_K, 1, DIM);
        gemmini_extended_compute_preloaded(a, GARBAGE_ADDR, TILE_K, DIM, DIM, DIM);
    } else {
        gemmini_extended_preload(GARBAGE_ADDR, c, 1, TILE_K, 1, DIM);
        gemmini_extended_compute_accumulated(a, GARBAGE_ADDR, TILE_K, DIM, DIM, DIM);
    }
}

static void compute_batch(void)
{
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int m = 0; m < M_TILES; ++m) {
            for (int k = 0; k < K_TILES; ++k) {
                const uint32_t a = (uint32_t)((m * K_TILES + k) * DIM);
                uint32_t c = ACC_ADDRESS | (uint32_t)(repeat * ROWS + m * DIM);
                if (k != 0) {
                    c |= ACC_ADD;
                }
                compute_tile(a, c, repeat == 0 && m == 0 && k == 0);
            }
        }
    }
    gemmini_fence();
}

static void move_and_restore_outputs(void)
{
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int m = 0; m < M_TILES; ++m) {
            const uint32_t c = ACC_ADDRESS | ACC_FULL_WIDTH | (uint32_t)(repeat * ROWS + m * DIM);
            gemmini_extended_mvout(&output[repeat][m * DIM][0], c, 1, DIM);
        }
    }
    gemmini_fence();
    __asm__ __volatile__("" ::: "memory");
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int row = 0; row < ROWS; ++row) {
            result[repeat][row] = (float)output[repeat][row][0] * 0.125f;
        }
    }
}

int main(void)
{
    make_fixture();
    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(acc_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);

    /* Warm up one tile in an ACC region disjoint from all reported outputs. */
    pack_and_move_inputs();
    compute_tile(0, ACC_ADDRESS | (REPEATS * ROWS), 1);
    gemmini_fence();

    const uint64_t e2e_start = gemmini_rdcycle();
    const uint64_t e2e_inst_start = gemmini_rdinstret();
    pack_and_move_inputs();
    const uint64_t kernel_start = gemmini_rdcycle();
    const uint64_t kernel_inst_start = gemmini_rdinstret();
    compute_batch();
    const uint64_t kernel_inst_end = gemmini_rdinstret();
    const uint64_t kernel_end = gemmini_rdcycle();
    move_and_restore_outputs();
    const uint64_t e2e_inst_end = gemmini_rdinstret();
    const uint64_t e2e_end = gemmini_rdcycle();

    int mismatch = 0;
    int nonfinite = 0;
    float max_error = 0.0f;
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        for (int row = 0; row < ROWS; ++row) {
            const int wrong_fp32 = gemmini_check_f32(result[repeat][row], reference[row],
                                                    0.0f, &max_error, &nonfinite);
            const int wrong_int32 = output[repeat][row][0] != (int32_t)(reference[row] * 8.f);
            mismatch += wrong_fp32 || wrong_int32;
        }
    }

    printf("ONCHIP_REPEATS=%d\nONCHIP_WORK_PER_FIXTURE=%d\nOUTPUTS_CHECKED=%d\n",
           REPEATS, WORK_PER_FIXTURE, REPEATS * ROWS);
    printf("PHASE_PACK_AND_MVIN_CYCLES=%lu\nPHASE_ONCHIP_CYCLES=%lu\nPHASE_MVOUT_AND_RESTORE_CYCLES=%lu\n",
           (unsigned long)(kernel_start - e2e_start), (unsigned long)(kernel_end - kernel_start),
           (unsigned long)(e2e_end - kernel_end));
    return gemmini_emit_report(CASE_ID, "gemmini_rocc", SCALE_DESC, "item",
                               REPEATS * WORK_PER_FIXTURE,
                               kernel_end - kernel_start, kernel_inst_end - kernel_inst_start,
                               e2e_end - e2e_start, e2e_inst_end - e2e_inst_start,
                               mismatch, nonfinite, gemmini_abs_f32_to_u32_e6(max_error),
                               "WS INT8; inputs resident; reused weights; accumulator outputs; timed issue, compute, fence; DMA separate");
}
