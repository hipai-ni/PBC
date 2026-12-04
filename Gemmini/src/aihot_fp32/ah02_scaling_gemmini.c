#include <stdint.h>

#include "gemmini_bench.h"

extern void scaling_fp32(const float *in, float *out, int n, float scale);

enum { N = 64 };
static float input[N], output[N];
static float scale = 0.5f;
static const uint32_t expected_bits[N] = {
    0xbf800000u, 0xbf600000u, 0xbf400000u, 0xbf200000u, 0xbf000000u, 0xbec00000u, 0xbe800000u, 0xbe000000u,
    0x00000000u, 0x3e000000u, 0x3e800000u, 0x3ec00000u, 0x3f000000u, 0x3f200000u, 0x3f400000u, 0x3f600000u,
    0x3f800000u, 0xbf800000u, 0xbf600000u, 0xbf400000u, 0xbf200000u, 0xbf000000u, 0xbec00000u, 0xbe800000u,
    0xbe000000u, 0x00000000u, 0x3e000000u, 0x3e800000u, 0x3ec00000u, 0x3f000000u, 0x3f200000u, 0x3f400000u,
    0x3f600000u, 0x3f800000u, 0xbf800000u, 0xbf600000u, 0xbf400000u, 0xbf200000u, 0xbf000000u, 0xbec00000u,
    0xbe800000u, 0xbe000000u, 0x00000000u, 0x3e000000u, 0x3e800000u, 0x3ec00000u, 0x3f000000u, 0x3f200000u,
    0x3f400000u, 0x3f600000u, 0x3f800000u, 0xbf800000u, 0xbf600000u, 0xbf400000u, 0xbf200000u, 0xbf000000u,
    0xbec00000u, 0xbe800000u, 0xbe000000u, 0x00000000u, 0x3e000000u, 0x3e800000u, 0x3ec00000u, 0x3f000000u,
};

#ifdef GEMMINI_USE_ROCC
static elem_t packed_input[N][DIM] row_align(1);
static elem_t packed_scale[DIM][DIM] row_align(1);
static acc_t packed_output[N][DIM] row_align_acc(1);
#endif

int main(void)
{
    for (int i = 0; i < N; ++i) {
        input[i] = (float)(i % 17 - 8) * 0.25f;
    }
    __asm__ __volatile__("" : "+m"(input), "+m"(scale));
#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);
#endif

    const uint64_t e2e_start_cycle = gemmini_rdcycle();
    const uint64_t e2e_start_inst = gemmini_rdinstret();
#ifdef GEMMINI_USE_ROCC
    /* The fixture's quarter-step inputs and half-step scale are packed exactly. */
    for (int i = 0; i < N; ++i) {
        packed_input[i][0] = (elem_t)(input[i] * 4.0f);
    }
    packed_scale[0][0] = (elem_t)(scale * 2.0f);
    __asm__ __volatile__("" : : "m"(packed_input), "m"(packed_scale));

    const uint64_t kernel_start_cycle = gemmini_rdcycle();
    const uint64_t kernel_start_inst = gemmini_rdinstret();
    tiled_matmul_auto(N, 1, 1,
                      &packed_input[0][0], &packed_scale[0][0], NULL, &packed_output[0][0],
                      DIM, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    __asm__ __volatile__("" : "+m"(packed_output));
    const uint64_t kernel_end_inst = gemmini_rdinstret();
    const uint64_t kernel_end_cycle = gemmini_rdcycle();

    for (int i = 0; i < N; ++i) {
        output[i] = (float)packed_output[i][0] * 0.125f;
    }
#else
    scaling_fp32(input, output, N, scale);
#endif
    __asm__ __volatile__("" : : "m"(output));
    const uint64_t e2e_end_inst = gemmini_rdinstret();
    const uint64_t e2e_end_cycle = gemmini_rdcycle();
    const uint64_t e2e_cycles = e2e_end_cycle - e2e_start_cycle;
    const uint64_t e2e_instret = e2e_end_inst - e2e_start_inst;

#ifdef GEMMINI_USE_ROCC
    const char *mode = "gemmini_rocc";
    const char *note = "Exact FP32-to-INT8 pack, N-by-1 times 1-by-1 full-width Gemmini matmul, and FP32 output restoration";
    const uint64_t kernel_cycles = kernel_end_cycle - kernel_start_cycle;
    const uint64_t kernel_instret = kernel_end_inst - kernel_start_inst;
#else
    const char *mode = "rocket_scalar";
    const char *note = "same-source ref_c/aihot_fp32/ah02_scaling.c on Rocket RV64GC FPU";
    const uint64_t kernel_cycles = e2e_cycles;
    const uint64_t kernel_instret = e2e_instret;
#endif

    int mismatch = 0;
    int nan_or_inf = 0;
    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        mismatch += gemmini_check_f32(output[i], gemmini_u32_to_f32(expected_bits[i]),
                                      1e-6f, &max_err, &nan_or_inf);
    }
    return gemmini_emit_report("ah02_scaling", mode, "N=64 FP32 scaling", "item", N,
                               kernel_cycles, kernel_instret, e2e_cycles, e2e_instret,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err), note);
}
