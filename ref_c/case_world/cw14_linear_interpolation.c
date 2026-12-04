/* ============================================================================
 * File: cw14_linear_interpolation.c
 * Description:
 *     Piecewise linear interpolation in FP32 over non-decreasing knots xp[0..n-1].
 *     Clamps x outside [xp[0], xp[n-1]]. Returns 0.0f when n <= 0, yp[i] if den == 0.0f.
 * Revision:
 *     r0p0: Integer Q15 version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with multi-segment & boundary selftest. 2026/11/26
 * ============================================================================ */

float linear_interpolation(const float *xp, const float *yp, int n, float x)
{
    int i;
    if (n <= 0) {
        return 0.0f;
    }
    if (x <= xp[0]) {
        return yp[0];
    }
    if (x >= xp[n - 1]) {
        return yp[n - 1];
    }
    for (i = 0; i < n - 1; ++i) {
        if (x >= xp[i] && x <= xp[i + 1]) {
            float den = xp[i + 1] - xp[i];
            float t;
            if (den == 0.0f) {
                return yp[i];
            }
            t = (x - xp[i]) / den;
            return yp[i] * (1.0f - t) + yp[i + 1] * t;
        }
    }
    return yp[n - 1];
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>

int main(void)
{
    const float xp[6] = {-4.0f, -1.0f, 0.0f, 2.5f, 2.5f, 10.0f};
    const float yp[6] = {10.0f, -2.0f, 0.0f, 5.0f, 7.0f, 22.0f};
    int fail = 0;

    if (fabsf(linear_interpolation(xp, yp, 6, -6.0f) - 10.0f) > 1e-6f) fail = 1;
    if (fabsf(linear_interpolation(xp, yp, 6, -2.5f) - 4.0f) > 1e-6f) fail = 1;
    if (fabsf(linear_interpolation(xp, yp, 6, 1.25f) - 2.5f) > 1e-6f) fail = 1;
    if (fabsf(linear_interpolation(xp, yp, 6, 2.5f) - 5.0f) > 1e-6f) fail = 1;
    if (fabsf(linear_interpolation(xp, yp, 6, 6.25f) - 14.5f) > 1e-5f) fail = 1;
    if (fabsf(linear_interpolation(xp, yp, 6, 12.0f) - 22.0f) > 1e-6f) fail = 1;
    if (linear_interpolation(xp, yp, 0, 1.0f) != 0.0f) fail = 1;

    printf("linear_interpolation(fp32, n=6): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
