#include "gemmini_bench.h"

extern float L2Distance(const float *a, const float *b, int n);

enum { N = 32 };
static float a[N], b[N];

int main(void)
{
    float a_scale = gemmini_u32_to_f32(0x3e2e147bu);
    float b_scale = gemmini_u32_to_f32(0x3db851ecu);
    for (int i = 0; i < N; ++i) {
        a[i] = (float)((47 * i) % 83 - 41) * a_scale;
        b[i] = (float)((13 * i) % 61 - 30) * b_scale;
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    float output = L2Distance(a, b, N);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    /* FP64 norm of the fixed binary32 inputs, rounded once to binary32. */
    const float expected = 0x1.96f9bap+4f;
    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = gemmini_check_f32(output, expected, 1e-5f, &max_err, &nan_or_inf);
    return gemmini_emit_report("cw21_L2Distance", "rocket_scalar",
                               "N=32 FP32 L2 distance input pairs",
                               "pair", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; independently evaluated FP64 norm");
}
