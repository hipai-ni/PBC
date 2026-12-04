/* Same-source FP32 row reduction, or exact INT8 GEMV with an all-ones column. */
#include "gemmini_bench.h"

extern void reduce_fp32(const float *in, float *out, int rows, int cols);

enum { ROWS = 32, COLS = 32 };
static float input[ROWS * COLS];
static float output[ROWS];
static const uint32_t expected_bits[ROWS] = {
    0xbff00000u, 0xbfb00000u, 0xbf600000u, 0xbec00000u, 0x3e000000u, 0x3f200000u, 0x3f900000u, 0x3fd00000u,
    0x00000000u, 0xbfd00000u, 0xbf900000u, 0xbf200000u, 0xbe000000u, 0x3ec00000u, 0x3f600000u, 0x3fb00000u,
    0x3ff00000u, 0xbff00000u, 0xbfb00000u, 0xbf600000u, 0xbec00000u, 0x3e000000u, 0x3f200000u, 0x3f900000u,
    0x3fd00000u, 0x00000000u, 0xbfd00000u, 0xbf900000u, 0xbf200000u, 0xbe000000u, 0x3ec00000u, 0x3f600000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t packed[ROWS][COLS] row_align(1);
static elem_t ones[COLS][DIM] row_align(1);
static acc_t accumulated[ROWS][DIM] row_align_acc(1);
#endif

int main(void)
{
    uint64_t kernel_start, kernel_end, kernel_inst_start, kernel_inst_end;
    uint64_t e2e_start, e2e_end, e2e_inst_start, e2e_inst_end;

    for (int i = 0; i < ROWS * COLS; ++i) {
        input[i] = (float)(i % 17 - 8) * 0.125f;
    }
    __asm__ __volatile__("" : "+m"(input));

#ifdef GEMMINI_USE_ROCC
    const char *mode = "gemmini_rocc";
    const char *note = "Original FP32 row sums via Gemmini WS GEMV with an all-ones column; E2E includes exact scale-8 packing and output restoration";

    gemmini_flush(0);
    e2e_start = gemmini_rdcycle();
    e2e_inst_start = gemmini_rdinstret();
    for (int r = 0; r < ROWS; ++r) {
        for (int c = 0; c < COLS; ++c) {
            packed[r][c] = (elem_t)(input[r * COLS + c] * 8.f);
        }
    }
    for (int c = 0; c < COLS; ++c) {
        ones[c][0] = 1;
    }
    __asm__ __volatile__("" : : "m"(packed), "m"(ones));

    kernel_start = gemmini_rdcycle();
    kernel_inst_start = gemmini_rdinstret();
    tiled_matmul_auto(ROWS, 1, COLS,
                      &packed[0][0], &ones[0][0], NULL, &accumulated[0][0],
                      COLS, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    __asm__ __volatile__("" : "+m"(accumulated));
    kernel_inst_end = gemmini_rdinstret();
    kernel_end = gemmini_rdcycle();

    for (int r = 0; r < ROWS; ++r) {
        output[r] = (float)accumulated[r][0] * 0.125f;
    }
    __asm__ __volatile__("" : : "m"(output));
    e2e_inst_end = gemmini_rdinstret();
    e2e_end = gemmini_rdcycle();
#else
    const char *mode = "rocket_scalar";
    const char *note = "Same-source ref_c/aihot_fp32/ah05_reduce.c on Rocket RV64GC FPU";

    kernel_start = gemmini_rdcycle();
    kernel_inst_start = gemmini_rdinstret();
    reduce_fp32(input, output, ROWS, COLS);
    kernel_inst_end = gemmini_rdinstret();
    kernel_end = gemmini_rdcycle();
    e2e_start = kernel_start;
    e2e_end = kernel_end;
    e2e_inst_start = kernel_inst_start;
    e2e_inst_end = kernel_inst_end;
#endif

    float max_error = 0.f;
    int nonfinite = 0;
    int mismatches = 0;
    for (int r = 0; r < ROWS; ++r) {
        mismatches += gemmini_check_f32(output[r], gemmini_u32_to_f32(expected_bits[r]),
                                        1e-6f, &max_error, &nonfinite);
    }
    return gemmini_emit_report("ah05_reduce", mode, "32x32 FP32 row sum reduce (1024 inputs)",
                               "item", ROWS * COLS, kernel_end - kernel_start,
                               kernel_inst_end - kernel_inst_start,
                               e2e_end - e2e_start, e2e_inst_end - e2e_inst_start,
                               mismatches, nonfinite, gemmini_abs_f32_to_u32_e6(max_error), note);
}
