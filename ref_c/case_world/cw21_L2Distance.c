/* ============================================================================
 * File: cw21_L2Distance.c
 * Description:
 *     Euclidean L2 distance in FP32: sqrtf(sum_{i=0}^{n-1} (a[i] - b[i])^2).
 *     n <= 0 returns 0.0f.
 * Revision:
 *     r0p0: Integer floor-sqrt version without selftest. 2026/10/04
 *     r0p1: Restore native FP32 clean C with multi-case selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>

float L2Distance(const float *a, const float *b, int n)
{
    int i;
    float s = 0.0f;
    if (n <= 0) {
        return 0.0f;
    }
    for (i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return sqrtf(s);
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    float a[32], b[32];
    int i;
    int fail = 0;
    double ref_s = 0.0;

    for (i = 0; i < 32; ++i) {
        a[i] = (float)(i - 16) * 0.25f;
        b[i] = (float)((i * 3) % 11 - 5) * 0.5f;
        {
            double d = (double)a[i] - (double)b[i];
            ref_s += d * d;
        }
    }
    if (fabs((double)L2Distance(a, b, 32) - sqrt(ref_s)) > 1e-4) fail = 1;

    /* Zero distance. */
    if (L2Distance(a, a, 32) != 0.0f) fail = 1;

    /* Exact 3-4-5 triangle. */
    {
        const float p[2] = {1.0f, -2.0f};
        const float q[2] = {4.0f, 2.0f};
        if (fabsf(L2Distance(p, q, 2) - 5.0f) > 1e-6f) fail = 1;
    }

    if (L2Distance(a, b, 0) != 0.0f) fail = 1;

    printf("L2Distance(fp32, n=32/2/0): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
