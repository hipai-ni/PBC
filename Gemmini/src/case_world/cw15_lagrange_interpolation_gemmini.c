#include "gemmini_bench.h"

extern float lagrange_interpolation(const float *xp, const float *yp, int n, float x);

enum { N = 4, FACTORS = N * (N - 1) };
static const float xp[N] = {-2.0f, -0.5f, 1.0f, 3.0f};
static const float yp[N] = {-17.0f, -4.4375f, -2.0f, 3.0f};

int main(void)
{
    /* Oracle: evaluate the known cubic x^3/2 - 3*x^2/2 + 2*x - 3 at x=1/4. */
    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    float output = lagrange_interpolation(xp, yp, N, 0.25f);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = gemmini_check_f32(output, -2.5859375f, 1e-5f, &max_err, &nan_or_inf);
    return gemmini_emit_report("cw15_lagrange_interpolation", "rocket_scalar",
                               "N=4 knots FP32 cubic Lagrange interpolation, x=0.25",
                               "factor", FACTORS, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; exact cubic value");
}
