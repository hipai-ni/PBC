/* ============================================================================
 * File: cw24_BatchNorm.c
 * Description:
 *     Inference 1D BatchNorm in FP32:
 *         inv = 1.0f / sqrtf(var + eps)
 *         y[i] = gamma * (x[i] - mean) * inv + beta
 *     n <= 0 writes nothing. Exact in-place (x == y) is valid.
 * Revision:
 *     r0p0: Integer fused affine reference. 2026/09/19
 *     r0p1: Restore native FP32 clean C with standalone selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>

void BatchNorm(const float *x, float *y, int n,
               float mean, float var, float gamma, float beta, float eps)
{
    int i;
    float inv;
    if (n <= 0) {
        return;
    }
    inv = 1.0f / sqrtf(var + eps);
    for (i = 0; i < n; ++i) {
        y[i] = gamma * (x[i] - mean) * inv + beta;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    float x[32], y[32];
    const float mean = 1.25f;
    const float var = 3.99f;
    const float eps = 0.01f; /* var + eps = 4.0f -> sqrt = 2.0f */
    const float gamma = 1.5f;
    const float beta = -0.75f;
    int i;
    int fail = 0;

    for (i = 0; i < 32; ++i) {
        x[i] = (float)(i - 16) * 0.5f;
    }
    BatchNorm(x, y, 32, mean, var, gamma, beta, eps);

    for (i = 0; i < 32; ++i) {
        double ref = (double)gamma * ((double)x[i] - (double)mean) / sqrt((double)var + (double)eps) + (double)beta;
        if (fabs((double)y[i] - ref) > 1e-5) {
            fail = 1;
        }
    }

    printf("BatchNorm(fp32, n=32): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
