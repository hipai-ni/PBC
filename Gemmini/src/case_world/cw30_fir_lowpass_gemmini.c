#include "gemmini_bench.h"

extern void fir_lowpass(const int32_t *x, int32_t n, const int32_t *b, int32_t taps, int32_t *y);

enum { N = 16, TAPS = 4 };

#ifdef GEMMINI_USE_ROCC
static elem_t windows[N][DIM] row_align(1);
static elem_t weights[TAPS][DIM] row_align(1);
static acc_t product[N][DIM] row_align_acc(1);
#endif

int main(void)
{
    static int32_t input[N] = {2, -3, 4, 1, -5, 6, 0, -2, 7, 3, -1, 8, -4, 5, 2, -6};
    static int32_t coefficients[TAPS] = {1, 2, -3, 4};
    static const int32_t expected[N] = {2, 1, -8, 26, -27, 9, 31, -40, 27, 23, -24, 25, 27, -31, 56, -33};
    int32_t output[N] = {0};
    __asm__ __volatile__("" : "+m"(input), "+m"(coefficients));

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);
#endif
    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();

#ifdef GEMMINI_USE_ROCC
    /* Each output is the dot product of a zero-padded causal window and the taps. */
    for (int i = 0; i < N; ++i) {
        for (int t = 0; t < TAPS; ++t) {
            windows[i][t] = i >= t ? (elem_t)input[i - t] : 0;
        }
    }
    for (int t = 0; t < TAPS; ++t) {
        weights[t][0] = (elem_t)coefficients[t];
    }

    const uint64_t kernel_start_cycle = gemmini_rdcycle();
    const uint64_t kernel_start_inst = gemmini_rdinstret();
    tiled_matmul_auto(N, 1, TAPS, &windows[0][0], &weights[0][0], NULL, &product[0][0],
                      DIM, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    __asm__ __volatile__("" : "+m"(product));
    const uint64_t kernel_instret = gemmini_rdinstret() - kernel_start_inst;
    const uint64_t kernel_cycles = gemmini_rdcycle() - kernel_start_cycle;

    for (int i = 0; i < N; ++i) {
        output[i] = product[i][0];
    }
    const char *mode = "gemmini_rocc";
    const char *note = "Exact INT8 fixture; E2E includes causal window packing, zero padding and output copy; kernel boundaries differ";
#else
    fir_lowpass(input, N, coefficients, TAPS, output);
    const char *mode = "rocket_scalar";
    const char *note = "direct fir_lowpass call; exact causal convolution";
#endif

    __asm__ __volatile__("" : : "m"(output));
    const uint64_t e2e_instret = gemmini_rdinstret() - start_inst;
    const uint64_t e2e_cycles = gemmini_rdcycle() - start_cycle;
#ifndef GEMMINI_USE_ROCC
    const uint64_t kernel_instret = e2e_instret;
    const uint64_t kernel_cycles = e2e_cycles;
#endif

    int mismatch = 0;
    for (int i = 0; i < N; ++i) {
        mismatch += output[i] != expected[i];
    }

    return gemmini_emit_report("cw30_fir_lowpass", mode, "16 int32 samples, 4 taps",
                               "sample", N, kernel_cycles, kernel_instret,
                               e2e_cycles, e2e_instret, mismatch, 0, 0, note);
}
