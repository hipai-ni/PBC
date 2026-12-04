/* ============================================================================
 * File: cw17_solve3.c
 * Description:
 *     3x3 linear system solver A*x = b via Gauss-Jordan elimination with partial
 *     pivoting in FP32. Returns -1 if a pivot satisfies |pivot| < 1e-8f, else 0.
 * Revision:
 *     r0p0: Integerized version without selftest. 2026/10/04
 *     r0p1: Restore native FP32 clean C with pivoting & singular selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>

int solve3(const float A[3][3], const float b[3], float x[3])
{
    float M[3][4];
    int i, j, k;

    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            M[i][j] = A[i][j];
        }
        M[i][3] = b[i];
    }

    for (k = 0; k < 3; ++k) {
        int piv = k;
        float diag;
        for (i = k + 1; i < 3; ++i) {
            if (fabsf(M[i][k]) > fabsf(M[piv][k])) {
                piv = i;
            }
        }
        if (fabsf(M[piv][k]) < 1e-8f) {
            return -1;
        }
        if (piv != k) {
            for (j = k; j < 4; ++j) {
                float t = M[k][j];
                M[k][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        diag = M[k][k];
        for (j = k; j < 4; ++j) {
            M[k][j] /= diag;
        }
        for (i = 0; i < 3; ++i) {
            float f;
            if (i == k) {
                continue;
            }
            f = M[i][k];
            for (j = k; j < 4; ++j) {
                M[i][j] -= f * M[k][j];
            }
        }
    }

    for (i = 0; i < 3; ++i) {
        x[i] = M[i][3];
    }
    return 0;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* Requires row swap at k=0 (A[0][0] == 0). True solution: x = {2.0, -1.5, 0.5}. */
    const float A[3][3] = {
        {0.0f,  2.0f, -1.0f},
        {3.0f, -1.0f,  2.0f},
        {1.0f,  4.0f,  1.0f}
    };
    const float b[3] = {-3.5f, 8.5f, -3.5f};
    const float singular[3][3] = {
        {1.0f, 2.0f, 3.0f},
        {2.0f, 4.0f, 6.0f},
        {0.0f, 1.0f, 1.0f}
    };
    float x[3];
    int fail = 0;

    if (solve3(A, b, x) != 0) fail = 1;
    if (fabsf(x[0] - 2.0f) > 1e-5f || fabsf(x[1] - (-1.5f)) > 1e-5f || fabsf(x[2] - 0.5f) > 1e-5f) {
        fail = 1;
    }
    if (solve3(singular, b, x) != -1) fail = 1;

    printf("solve3(fp32, pivoting+singular): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
