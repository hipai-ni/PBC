/* ============================================================================
 * File: cw31_kalman_filter.c
 * Description:
 *     1D scalar Kalman filter in FP32.
 *     Starts with x = z[0], p = 1.0f; guards n <= 0 and (p_pred + r) == 0.0f.
 * Revision:
 *     r0p0: Integer Q15 version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with 8-step tracking selftest. 2026/11/26
 * ============================================================================ */

void kalman_filter(const float *z, int n, float q, float r,
                   float *x_est, float *p_est)
{
    int i;
    float x, p;
    if (n <= 0) {
        return;
    }
    x = z[0];
    p = 1.0f;
    for (i = 0; i < n; ++i) {
        float x_pred = x;
        float p_pred = p + q;
        float den = p_pred + r;
        float K = (den == 0.0f) ? 1.0f : (p_pred / den);
        x = x_pred + K * (z[i] - x_pred);
        p = (1.0f - K) * p_pred;
        x_est[i] = x;
        p_est[i] = p;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>

int main(void)
{
    const float z[8] = {4.0f, 4.6f, 4.9f, 5.1f, 4.8f, 5.2f, 5.05f, 4.95f};
    float xe[8], pe[8];
    const float q = 0.05f;
    const float r = 0.25f;
    double rx = z[0], rp = 1.0;
    int i;
    int fail = 0;

    kalman_filter(z, 8, q, r, xe, pe);

    for (i = 0; i < 8; ++i) {
        double pp = rp + q;
        double K = pp / (pp + r);
        rx = rx + K * (z[i] - rx);
        rp = (1.0 - K) * pp;
        if (fabs((double)xe[i] - rx) > 1e-5 || fabs((double)pe[i] - rp) > 1e-5) {
            fail = 1;
        }
    }
    if (pe[7] <= 0.0f || pe[7] >= pe[0]) {
        fail = 1;
    }

    printf("kalman_filter(fp32, n=8): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
