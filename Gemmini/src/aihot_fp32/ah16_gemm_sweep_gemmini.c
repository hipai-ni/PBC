#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

#ifndef MATRIX_N
#error "Set MATRIX_N to 64 or 128"
#endif
#ifndef MATRIX_REPEATS
#error "Set MATRIX_REPEATS to the number of timed calls"
#endif

#define STRINGIFY_VALUE(x) #x
#define STRINGIFY(x) STRINGIFY_VALUE(x)

_Static_assert(MATRIX_N % DIM == 0, "whole Gemmini tiles only");
_Static_assert(sizeof(elem_t) == sizeof(int8_t) && (elem_t)-1 < 0,
               "requires signed INT8 Gemmini inputs");
_Static_assert(sizeof(acc_t) == sizeof(int32_t) && (acc_t)-1 < 0,
               "requires signed INT32 Gemmini accumulators");
_Static_assert(MATRIX_REPEATS >= 2, "at least two timed calls are required");

#include "ah16_gemm_sweep_fixture.h"

static acc_t result[MATRIX_REPEATS][MATRIX_N * MATRIX_N] row_align_acc(1);

static void run_matmul(acc_t *output)
{
    tiled_matmul_auto(MATRIX_N, MATRIX_N, MATRIX_N,
                      input_a, input_b, NULL, output,
                      MATRIX_N, MATRIX_N, MATRIX_N, MATRIX_N,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    gemmini_fence();
}

int main(void)
{
    uint64_t call_cycles[MATRIX_REPEATS];
    uint64_t total_cycles = 0;
    uint64_t total_instret = 0;
    const uint64_t macs_per_call = (uint64_t)MATRIX_N * MATRIX_N * MATRIX_N;
    int mismatch = 0;

    for (int launch = 0; launch < MATRIX_REPEATS; ++launch) {
        for (int index = 0; index < MATRIX_N * MATRIX_N; ++index) {
            result[launch][index] = INT32_MIN;
        }
    }

    gemmini_flush(0);
    gemmini_fence();
    for (int launch = 0; launch < MATRIX_REPEATS; ++launch) {
        const uint64_t inst_start = gemmini_rdinstret();
        const uint64_t cycle_start = gemmini_rdcycle();
        run_matmul(result[launch]);
        const uint64_t cycle_end = gemmini_rdcycle();
        const uint64_t inst_end = gemmini_rdinstret();

        call_cycles[launch] = cycle_end - cycle_start;
        total_cycles += call_cycles[launch];
        total_instret += inst_end - inst_start;
    }

    for (int launch = 0; launch < MATRIX_REPEATS; ++launch) {
        printf("MATRIX_CALL launch=%d cycles=%lu mac=%lu\n",
               launch + 1, (unsigned long)call_cycles[launch], (unsigned long)macs_per_call);
        for (int index = 0; index < MATRIX_N * MATRIX_N; ++index) {
            if (result[launch][index] != reference[index]) {
                if (mismatch < 8) {
                    printf("mismatch launch=%d row=%d col=%d observed=%d expected=%d\n",
                           launch + 1, index / MATRIX_N, index % MATRIX_N,
                           (int)result[launch][index], (int)reference[index]);
                }
                ++mismatch;
            }
        }
    }

    return gemmini_emit_report(
        "ah16_gemm_full_" STRINGIFY(MATRIX_N), "gemmini_rocc",
        STRINGIFY(MATRIX_N) " cubed INT8 x INT8 -> INT32 GEMM, " STRINGIFY(MATRIX_REPEATS) " calls",
        "MAC", macs_per_call * MATRIX_REPEATS,
        total_cycles, total_instret, total_cycles, total_instret, mismatch, 0, 0,
        "Benchmark API entry to fence return, summed across independent launches. "
        "Prepared INT8 inputs and exact INT32 output checks are outside timing. "
        "Full-width INT32 result, identity scaling, no addend, WS tiling.");
}
