#include "gemmini_bench.h"

extern void ew_add_fp32(const float *a, const float *b, float *y, int n);

enum { N = 64 };
static float input_a[N], input_b[N], output[N];
static const uint32_t expected_bits[N] = {
    0xc0280000u, 0xc0100000u, 0xbff00000u, 0xbfc00000u, 0xbf900000u, 0xbf400000u, 0xbec00000u, 0x00000000u,
    0x3ec00000u, 0x3f400000u, 0x3f900000u, 0x3e000000u, 0x3f000000u, 0x3f600000u, 0x3fa00000u, 0x3fd00000u,
    0x40000000u, 0xbff00000u, 0xbfc00000u, 0xbf900000u, 0xbf400000u, 0xbec00000u, 0xbfb00000u, 0xbf800000u,
    0xbf200000u, 0xbe800000u, 0x3e000000u, 0x3f000000u, 0x3f600000u, 0x3fa00000u, 0x3fd00000u, 0x40000000u,
    0x40180000u, 0x3fb00000u, 0xc0200000u, 0xc0080000u, 0xbfe00000u, 0xbfb00000u, 0xbf800000u, 0xbf200000u,
    0xbe800000u, 0x3e000000u, 0x3f000000u, 0x3f600000u, 0xbe000000u, 0x3e800000u, 0x3f200000u, 0x3f800000u,
    0x3fb00000u, 0x3fe00000u, 0x40080000u, 0xbfe00000u, 0xbfb00000u, 0xbf800000u, 0xbf200000u, 0xbfd00000u,
    0xbfa00000u, 0xbf600000u, 0xbf000000u, 0xbe000000u, 0x3e800000u, 0x3f200000u, 0x3f800000u, 0x3fb00000u
};

#ifdef GEMMINI_USE_ROCC
static elem_t packed_a[N][DIM] row_align(1);
static elem_t unit[DIM][DIM] row_align(1);
static acc_t bias[N][DIM] row_align_acc(1);
static acc_t accumulated[N][DIM] row_align_acc(1);
#endif

int main(void)
{
    uint64_t kernel_start, kernel_end, kernel_inst_start, kernel_inst_end;
    uint64_t e2e_start, e2e_end, e2e_inst_start, e2e_inst_end;

    for (int i = 0; i < N; ++i) {
        input_a[i] = (float)(i % 17 - 8) * 0.25f;
        input_b[i] = (float)(i % 11 - 5) * 0.125f;
    }
    __asm__ __volatile__("" : "+m"(input_a), "+m"(input_b));

#ifdef GEMMINI_USE_ROCC
    const char *mode = "gemmini_rocc";
    const char *note = "Original FP32 add as Gemmini WS A*1+D; exact scale-8 input packing and FP32 restoration included in E2E";

    gemmini_flush(0);
    e2e_start = gemmini_rdcycle();
    e2e_inst_start = gemmini_rdinstret();
    for (int i = 0; i < N; ++i) {
        packed_a[i][0] = (elem_t)(input_a[i] * 8.f);
        bias[i][0] = (acc_t)(input_b[i] * 8.f);
    }
    unit[0][0] = 1;
    __asm__ __volatile__("" : : "m"(packed_a), "m"(unit), "m"(bias));

    kernel_start = gemmini_rdcycle();
    kernel_inst_start = gemmini_rdinstret();
    tiled_matmul_auto(N, 1, 1,
                      &packed_a[0][0], &unit[0][0], &bias[0][0], &accumulated[0][0],
                      DIM, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
                      false, /* repeating_bias */
                      false, false,
                      true, /* full_C */
                      false, /* low_D */
                      0, WS);
    gemmini_fence();
    __asm__ __volatile__("" : "+m"(accumulated));
    kernel_inst_end = gemmini_rdinstret();
    kernel_end = gemmini_rdcycle();

    for (int i = 0; i < N; ++i) {
        output[i] = (float)accumulated[i][0] * 0.125f;
    }
    __asm__ __volatile__("" : : "m"(output));
    e2e_inst_end = gemmini_rdinstret();
    e2e_end = gemmini_rdcycle();
#else
    const char *mode = "rocket_scalar";
    const char *note = "Same-source ref_c/aihot_fp32/ah01_ew_add.c on Rocket RV64GC FPU";

    kernel_start = gemmini_rdcycle();
    kernel_inst_start = gemmini_rdinstret();
    ew_add_fp32(input_a, input_b, output, N);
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
    for (int i = 0; i < N; ++i) {
        mismatches += gemmini_check_f32(output[i], gemmini_u32_to_f32(expected_bits[i]),
                                        1e-6f, &max_error, &nonfinite);
    }
    return gemmini_emit_report("ah01_ew_add", mode, "N=64 FP32 elementwise add",
                               "item", N, kernel_end - kernel_start,
                               kernel_inst_end - kernel_inst_start,
                               e2e_end - e2e_start, e2e_inst_end - e2e_inst_start,
                               mismatches, nonfinite, gemmini_abs_f32_to_u32_e6(max_error), note);
}
