/* ============================================================================
 * File: cw16_least_square_linear.c
 * Description:
 *     Ordinary least-squares linear fit y = a*x + b in FP32.
 *     When n <= 0 or denominator (n*sxx - sx*sx) == 0.0f, writes a = 0.0f, b = 0.0f.
 * Revision:
 *     r0p0: Integerized version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with fractional/noisy/degenerate selftest. 2026/11/26
 * ============================================================================ */

void least_square_linear(const float *x, const float *y, int n, float *a, float *b)
{
    int i;
    float sx = 0.0f;
    float sy = 0.0f;
    float sxx = 0.0f;
    float sxy = 0.0f;
    float fn, den;

    if (n <= 0) {
        *a = 0.0f;
        *b = 0.0f;
        return;
    }
    for (i = 0; i < n; ++i) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    fn = (float)n;
    den = fn * sxx - sx * sx;
    if (den == 0.0f) {
        *a = 0.0f;
        *b = 0.0f;
        return;
    }
    *a = (fn * sxy - sx * sy) / den;
    *b = (sy - (*a) * sx) / fn;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>

int main(void)
{
    const float x0[8] = {-3.25f, -2.0f, -1.25f, 0.0f, 0.5f, 1.75f, 3.0f, 4.25f};
    const float y0[8] = {6.125f, 4.25f, 3.125f, 1.25f, 0.5f, -1.375f, -3.25f, -5.125f};
    const float x1[8] = {-2.1f, -1.6f, -0.35f, 0.2f, 1.4f, 1.9f, 3.2f, 4.1f};
    const float y1[8] = {1.7f, 1.0f, -0.2f, -0.8f, -2.6f, -2.1f, -4.4f, -5.05f};
    const float xc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float yc[4] = {-2.0f, 3.0f, 1.0f, 6.0f};
    float a, b;
    int fail = 0;

    least_square_linear(x0, y0, 8, &a, &b);
    if (fabsf(a - (-1.5f)) > 1e-6f || fabsf(b - 1.25f) > 1e-6f) fail = 1;

    least_square_linear(x1, y1, 8, &a, &b);
    if (!(a < -1.0f && a > -1.2f && b < -0.5f && b > -0.8f)) fail = 1;

    least_square_linear(xc, yc, 4, &a, &b);
    if (a != 0.0f || b != 0.0f) fail = 1;

    least_square_linear(x0, y0, 0, &a, &b);
    if (a != 0.0f || b != 0.0f) fail = 1;

    printf("least_square_linear(fp32, 4 cases): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
