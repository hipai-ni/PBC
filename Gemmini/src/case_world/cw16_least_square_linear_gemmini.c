#include "gemmini_bench.h"

extern void least_square_linear(const float *x, const float *y, int n,
                                float *slope, float *intercept);

enum { N = 8 };
static const float x[N] = {-3.25f, -2.0f, -1.25f, 0.0f, 0.5f, 1.75f, 3.0f, 4.25f};
static const float y[N] = {6.125f, 4.25f, 3.125f, 1.25f, 0.5f, -1.375f, -3.25f, -5.125f};

int main(void)
{
    float slope = gemmini_u32_to_f32(0x7fc00000u);
    float intercept = slope;

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    least_square_linear(x, y, N, &slope, &intercept);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    /* The default samples lie exactly on y = -1.5*x + 1.25. */
    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = gemmini_check_f32(slope, -1.5f, 1e-6f, &max_err, &nan_or_inf);
    mismatch += gemmini_check_f32(intercept, 1.25f, 1e-6f, &max_err, &nan_or_inf);
    return gemmini_emit_report("cw16_least_square_linear", "rocket_scalar",
                               "N=8 FP32 least-squares samples",
                               "sample", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; slope and intercept of the known line");
}
