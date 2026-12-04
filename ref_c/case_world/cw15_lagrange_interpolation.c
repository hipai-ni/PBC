/* ============================================================================
 * File: cw15_lagrange_interpolation.c
 * Description:
 *     Lagrange polynomial interpolation in FP32.
 *     Returns 0.0f when n <= 0 or any duplicate knot causes den == 0.0f.
 * Revision:
 *     r0p0: Integer Q15 version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with cubic polynomial & zero-den selftest. 2026/11/26
 * ============================================================================ */

float lagrange_interpolation(const float *xp, const float *yp, int n, float x)
{
    int i, j;
    float y = 0.0f;
    if (n <= 0) {
        return 0.0f;
    }
    for (i = 0; i < n; ++i) {
        float li = 1.0f;
        for (j = 0; j < n; ++j) {
            float den;
            if (i == j) {
                continue;
            }
            den = xp[i] - xp[j];
            if (den == 0.0f) {
                return 0.0f;
            }
            li *= (x - xp[j]) / den;
        }
        y += yp[i] * li;
    }
    return y;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>

static float poly(float x)
{
    return 0.5f * x * x * x - 1.5f * x * x + 2.0f * x - 3.0f;
}

int main(void)
{
    const float xp[4] = {-2.0f, -0.5f, 1.0f, 3.0f};
    const float dup[3] = {1.0f, 1.0f, 2.0f};
    float yp[4];
    int i;
    int fail = 0;

    for (i = 0; i < 4; ++i) {
        yp[i] = poly(xp[i]);
    }
    if (fabsf(lagrange_interpolation(xp, yp, 4, 0.25f) - poly(0.25f)) > 1e-5f) fail = 1;
    if (fabsf(lagrange_interpolation(xp, yp, 4, 2.0f) - poly(2.0f)) > 1e-5f) fail = 1;
    if (lagrange_interpolation(dup, yp, 3, 1.5f) != 0.0f) fail = 1;
    if (lagrange_interpolation(xp, yp, 0, 1.0f) != 0.0f) fail = 1;

    printf("lagrange_interpolation(fp32, n=4): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
