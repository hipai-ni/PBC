#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

#ifndef CONV_OC
#error "Set CONV_OC to one of the configured output-channel counts"
#endif

#define STRINGIFY_VALUE(x) #x
#define STRINGIFY(x) STRINGIFY_VALUE(x)

_Static_assert(sizeof(elem_t) == sizeof(int8_t) && (elem_t)-1 < 0,
               "requires signed INT8 Gemmini inputs");
_Static_assert(sizeof(acc_t) == sizeof(int32_t) && (acc_t)-1 < 0,
               "requires signed INT32 Gemmini accumulators");

#include "ah23_conv_sweep_fixture.h"

enum {
    KERNEL = 3,
    OUTPUT_H = INPUT_H - KERNEL + 1,
    OUTPUT_W = INPUT_W - KERNEL + 1,
    PATCHES = OUTPUT_H * OUTPUT_W,
    FEATURES = INPUT_C * KERNEL * KERNEL,
    FEATURE_STRIDE = (FEATURES + DIM - 1) / DIM * DIM,
    OUTPUT_VALUES = CONV_OC * PATCHES,
};

_Static_assert(CONV_OC % DIM == 0 && PATCHES % DIM == 0,
               "output shape uses whole tiles");
_Static_assert(FEATURES * 128 * 128 < (1 << 24),
               "worst-case signed accumulation must be exact in FP32");

static elem_t weights[CONV_OC][FEATURE_STRIDE] row_align(1);
static elem_t columns[FEATURE_STRIDE][PATCHES] row_align(1);
static acc_t accum[OUTPUT_VALUES] row_align_acc(1);
static float output[OUTPUT_VALUES];

static void prepare_inputs(void)
{
    for (int oc = 0; oc < CONV_OC; ++oc) {
        for (int feature = 0; feature < FEATURES; ++feature) {
            weights[oc][feature] = (elem_t)(weights_fp[oc * FEATURES + feature] * 8.0f);
        }
        for (int feature = FEATURES; feature < FEATURE_STRIDE; ++feature) {
            weights[oc][feature] = 0;
        }
    }

    for (int ic = 0; ic < INPUT_C; ++ic) {
        for (int ky = 0; ky < KERNEL; ++ky) {
            for (int kx = 0; kx < KERNEL; ++kx) {
                const int feature = (ic * KERNEL + ky) * KERNEL + kx;
                for (int oy = 0; oy < OUTPUT_H; ++oy) {
                    for (int ox = 0; ox < OUTPUT_W; ++ox) {
                        const int pixel = (ic * INPUT_H + oy + ky) * INPUT_W + ox + kx;
                        columns[feature][oy * OUTPUT_W + ox] = (elem_t)(input_fp[pixel] * 8.0f);
                    }
                }
            }
        }
    }
    for (int feature = FEATURES; feature < FEATURE_STRIDE; ++feature) {
        for (int pixel = 0; pixel < PATCHES; ++pixel) {
            columns[feature][pixel] = 0;
        }
    }
}

int main(void)
{
    for (int i = 0; i < OUTPUT_VALUES; ++i) {
        accum[i] = INT32_MIN;
    }

    gemmini_flush(0);
    gemmini_fence();
    const uint64_t e2e_inst_start = gemmini_rdinstret();
    const uint64_t e2e_start = gemmini_rdcycle();
    prepare_inputs();

    const uint64_t invoke_inst_start = gemmini_rdinstret();
    const uint64_t invoke_start = gemmini_rdcycle();
    tiled_matmul_auto(CONV_OC, PATCHES, FEATURES,
                      &weights[0][0], &columns[0][0], NULL, accum,
                      FEATURE_STRIDE, PATCHES, PATCHES, PATCHES,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      true, false,
                      0, WS);
    gemmini_fence();
    const uint64_t invoke_end = gemmini_rdcycle();
    const uint64_t invoke_inst_end = gemmini_rdinstret();

    for (int i = 0; i < OUTPUT_VALUES; ++i) {
        output[i] = (float)accum[i] * 0x1p-6f;
    }
    __asm__ __volatile__("" : : "r"(output) : "memory");
    const uint64_t e2e_end = gemmini_rdcycle();
    const uint64_t e2e_inst_end = gemmini_rdinstret();

    int mismatch = 0;
    int nan_or_inf = 0;
    float max_err = 0.0f;
    for (int i = 0; i < OUTPUT_VALUES; ++i) {
        const float expected = (float)reference_accum[i] * 0x1p-6f;
        const int bad_f32 = gemmini_check_f32(output[i], expected, 0.0f, &max_err, &nan_or_inf);
        if (accum[i] != reference_accum[i] || bad_f32) {
            if (mismatch < 8) {
                printf("mismatch channel=%d oy=%d ox=%d accum=%d expected=%d\n",
                       i / PATCHES, i % PATCHES / OUTPUT_W, i % OUTPUT_W,
                       (int)accum[i], (int)reference_accum[i]);
            }
            ++mismatch;
        }
    }

    printf("PHASE_INPUT_PREP_CYCLES=%lu\n"
           "PHASE_INVOKE_TO_COMPLETE_CYCLES=%lu\n"
           "PHASE_OUTPUT_RESTORE_CYCLES=%lu\n",
           (unsigned long)(invoke_start - e2e_start),
           (unsigned long)(invoke_end - invoke_start),
           (unsigned long)(e2e_end - invoke_end));
    printf("CONV_GEMM_M=%d N=%d K=%d K_STRIDE=%d OUTPUT_VALUES=%d\n",
           CONV_OC, PATCHES, FEATURES, FEATURE_STRIDE, OUTPUT_VALUES);

    return gemmini_emit_report(
        "ah23_conv_full_" STRINGIFY(CONV_OC), "gemmini_rocc", CONV_SCALE_DESC,
        "MAC", (uint64_t)CONV_OC * PATCHES * FEATURES,
        invoke_end - invoke_start, invoke_inst_end - invoke_inst_start,
        e2e_end - e2e_start, e2e_inst_end - e2e_inst_start, mismatch, nan_or_inf,
        gemmini_abs_f32_to_u32_e6(max_err),
        "FP32 inputs and weights on the 1/8 grid. Input prep includes im2col, conversion "
        "to signed INT8 and zero padding of K stride. WS preserves full INT32 output. "
        "Recovery multiplies results by 1/64 and writes FP32 NCHW. Direct convolution reference outside timing.");
}
