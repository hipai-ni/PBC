#include "gemmini_bench.h"

extern float linear_interpolation(const float *xp, const float *yp, int n, float x);

enum { N = 6 };
static const float xp[N] = {-4.0f, -1.0f, 0.0f, 2.5f, 2.5f, 10.0f};
static const float yp[N] = {10.0f, -2.0f, 0.0f, 5.0f, 7.0f, 22.0f};

int main(void)
{
    /* The default query is the midpoint of the first segment. */
    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    float output = linear_interpolation(xp, yp, N, -2.5f);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = gemmini_check_f32(output, 4.0f, 1e-6f, &max_err, &nan_or_inf);
    return gemmini_emit_report("cw14_linear_interpolation", "rocket_scalar",
                               "N=6 knots FP32 linear interpolation, x=-2.5",
                               "knot", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; exact segment midpoint");
}
