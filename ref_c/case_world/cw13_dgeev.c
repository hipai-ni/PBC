/* ============================================================================
 * File: cw13_dgeev.c
 * Description:
 *     Jacobi eigensolver for a real symmetric n x n FP32 matrix A.
 *     Computes eigenvalues in eigval[n] and orthonormal eigenvectors (columns) in V[n*n].
 * Revision:
 *     r0p0: Integerized Q15 version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with non-diagonal 3x3 selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>
#include <stdlib.h>
#include <string.h>

void dgeev(int n, const float *A, float *eigval, float *V)
{
    int i, j, p, q, iter;
    const int max_iter = 50;
    float *B;
    float *Bp;
    float *Bq;

    if (n <= 0) {
        return;
    }
    B = (float *)malloc((size_t)n * (size_t)n * sizeof(float));
    Bp = (float *)malloc((size_t)n * sizeof(float));
    Bq = (float *)malloc((size_t)n * sizeof(float));
    if (!B || !Bp || !Bq) {
        free(B);
        free(Bp);
        free(Bq);
        return;
    }

    memcpy(B, A, (size_t)n * (size_t)n * sizeof(float));
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            V[i * n + j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    for (iter = 0; iter < max_iter; ++iter) {
        float max_off = 0.0f;
        p = 0;
        q = (n > 1) ? 1 : 0;
        for (i = 0; i < n; ++i) {
            for (j = i + 1; j < n; ++j) {
                float a = fabsf(B[i * n + j]);
                if (a > max_off) {
                    max_off = a;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-6f || p == q) {
            break;
        }
        {
            float app = B[p * n + p];
            float aqq = B[q * n + q];
            float apq = B[p * n + q];
            float phi = 0.5f * atan2f(2.0f * apq, app - aqq);
            float c = cosf(phi);
            float s = sinf(phi);

            for (i = 0; i < n; ++i) {
                Bp[i] = c * B[i * n + p] + s * B[i * n + q];
                Bq[i] = -s * B[i * n + p] + c * B[i * n + q];
            }
            for (i = 0; i < n; ++i) {
                B[i * n + p] = Bp[i];
                B[i * n + q] = Bq[i];
            }
            for (j = 0; j < n; ++j) {
                Bp[j] = c * B[p * n + j] + s * B[q * n + j];
                Bq[j] = -s * B[p * n + j] + c * B[q * n + j];
            }
            for (j = 0; j < n; ++j) {
                B[p * n + j] = Bp[j];
                B[q * n + j] = Bq[j];
            }
            B[p * n + q] = 0.0f;
            B[q * n + p] = 0.0f;

            for (i = 0; i < n; ++i) {
                float vip = V[i * n + p];
                float viq = V[i * n + q];
                V[i * n + p] = c * vip + s * viq;
                V[i * n + q] = -s * vip + c * viq;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        eigval[i] = B[i * n + i];
    }
    free(B);
    free(Bp);
    free(Bq);
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* Symmetric 3x3 matrix with off-diagonal entries: A * v_k = lambda_k * v_k */
    const float A[9] = {
        4.0f, 1.0f, -2.0f,
        1.0f, 3.0f,  0.5f,
       -2.0f, 0.5f,  2.0f
    };
    float eig[3];
    float V[9];
    int i, j, k;
    int fail = 0;

    dgeev(3, A, eig, V);

    /* Check A * V[:,k] == eig[k] * V[:,k] and V^T * V == I. */
    for (k = 0; k < 3; ++k) {
        for (i = 0; i < 3; ++i) {
            float lhs = 0.0f;
            for (j = 0; j < 3; ++j) {
                lhs += A[i * 3 + j] * V[j * 3 + k];
            }
            if (fabsf(lhs - eig[k] * V[i * 3 + k]) > 1e-4f) {
                fail = 1;
            }
        }
        for (j = 0; j < 3; ++j) {
            float dot = 0.0f;
            for (i = 0; i < 3; ++i) {
                dot += V[i * 3 + k] * V[i * 3 + j];
            }
            if (fabsf(dot - (k == j ? 1.0f : 0.0f)) > 1e-4f) {
                fail = 1;
            }
        }
    }

    printf("dgeev(fp32, 3x3): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
