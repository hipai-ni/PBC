#include "gemmini_bench.h"

extern void BatchNorm(const float *x, float *y, int n,
                      float mean, float var, float gamma, float beta, float eps);

enum { N = 32 };
static float input[N], output[N];

int main(void)
{
    for (int i = 0; i < N; ++i) {
        input[i] = (float)(i - 16) * 0.5f;
        output[i] = gemmini_u32_to_f32(0x7fc00000u);
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    BatchNorm(input, output, N, 1.25f, 3.99f, 1.5f, -0.75f, 0.01f);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = 0;
    for (int i = 0; i < N; ++i) {
        /* The default parameters reduce to y = 0.75*x - 1.6875. */
        float expected = 0.75f * input[i] - 1.6875f;
        mismatch += gemmini_check_f32(output[i], expected, 1e-6f, &max_err, &nan_or_inf);
    }
    return gemmini_emit_report("cw24_BatchNorm", "rocket_scalar",
                               "N=32 FP32 batch normalization",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; exact affine transform for all 32 outputs");
}
