#include "gemmini_bench.h"

extern int solve3(const float a[3][3], const float b[3], float x[3]);

enum { N = 3 };
static const float matrix[N][N] = {
    {0.0f, 2.0f, -1.0f},
    {3.0f, -1.0f, 2.0f},
    {1.0f, 4.0f, 1.0f},
};
static const float rhs[N] = {-3.5f, 8.5f, -3.5f};
static const float expected[N] = {2.0f, -1.5f, 0.5f};

int main(void)
{
    float output[N];
    for (int i = 0; i < N; ++i) {
        output[i] = gemmini_u32_to_f32(0x7fc00000u);
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    int status = solve3(matrix, rhs, output);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = status != 0;
    for (int i = 0; i < N; ++i) {
        mismatch += gemmini_check_f32(output[i], expected[i], 1e-5f, &max_err, &nan_or_inf);
    }
    return gemmini_emit_report("cw17_solve3", "rocket_scalar",
                               "3x3 FP32 pivoted linear system",
                               "system", 1, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; status and known three-component solution");
}
