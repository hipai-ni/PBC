/* ============================================================================
 * File: cw38_gaussian_elim.c
 * Description:
 *     4x4 linear system solver A*x = b via Gauss-Jordan elimination with partial
 *     pivoting in FP32. Returns -1 if a pivot satisfies |pivot| < 1e-8f, else 0.
 * Revision:
 *     r0p0: Integerized version with identity-only selftest. 2026/11/17
 *     r0p1: Align to native FP32 clean C with non-diagonal pivoting & singular selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>

int gaussian_elim4(const float A[4][4], const float b[4], float x[4])
{
    float M[4][5];
    int i, j, k;

    for (i = 0; i < 4; ++i) {
        for (j = 0; j < 4; ++j) {
            M[i][j] = A[i][j];
        }
        M[i][4] = b[i];
    }

    for (k = 0; k < 4; ++k) {
        int piv = k;
        float diag;
        for (i = k + 1; i < 4; ++i) {
            if (fabsf(M[i][k]) > fabsf(M[piv][k])) {
                piv = i;
            }
        }
        if (fabsf(M[piv][k]) < 1e-8f) {
            return -1;
        }
        if (piv != k) {
            for (j = k; j < 5; ++j) {
                float t = M[k][j];
                M[k][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        diag = M[k][k];
        for (j = k; j < 5; ++j) {
            M[k][j] /= diag;
        }
        for (i = 0; i < 4; ++i) {
            float f;
            if (i == k) {
                continue;
            }
            f = M[i][k];
            for (j = k; j < 5; ++j) {
                M[i][j] -= f * M[k][j];
            }
        }
    }

    for (i = 0; i < 4; ++i) {
        x[i] = M[i][4];
    }
    return 0;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* Non-diagonal 4x4 system requiring pivoting. True x = {1.0, -2.0, 0.5, 3.0}. */
    const float A[4][4] = {
        {0.0f,  2.0f, -4.0f,  1.0f},
        {2.0f,  1.0f,  2.0f, -1.0f},
        {1.0f, -1.0f,  0.0f,  2.0f},
        {3.0f,  0.5f,  2.0f,  1.0f}
    };
    const float b[4] = {-3.0f, -2.0f, 9.0f, 6.0f};
    const float singular[4][4] = {
        {1.0f, 0.0f, 2.0f, 1.0f},
        {2.0f, 0.0f, 4.0f, 2.0f},
        {0.0f, 1.0f, 1.0f, 0.0f},
        {1.0f, 1.0f, 0.0f, 1.0f}
    };
    float x[4];
    int fail = 0;

    if (gaussian_elim4(A, b, x) != 0) fail = 1;
    if (fabsf(x[0] - 1.0f) > 1e-5f || fabsf(x[1] - (-2.0f)) > 1e-5f
        || fabsf(x[2] - 0.5f) > 1e-5f || fabsf(x[3] - 3.0f) > 1e-5f) {
        fail = 1;
    }
    if (gaussian_elim4(singular, b, x) != -1) fail = 1;

    printf("gaussian_elim4(fp32, pivoting+singular): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
