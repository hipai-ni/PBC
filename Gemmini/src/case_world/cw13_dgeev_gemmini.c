#include "gemmini_bench.h"

extern void dgeev(int n, const float *a, float *eigval, float *vectors);

enum { N = 3 };
static const float matrix[N][N] = {
    {4.0f, 1.0f, -2.0f},
    {1.0f, 3.0f, 0.5f},
    {-2.0f, 0.5f, 2.0f},
};
static float eigenvalues[N], eigenvectors[N * N];

int main(void)
{
    float unset = gemmini_u32_to_f32(0x7fc00000u);
    for (int i = 0; i < N; ++i) {
        eigenvalues[i] = unset;
    }
    for (int i = 0; i < N * N; ++i) {
        eigenvectors[i] = unset;
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    dgeev(N, &matrix[0][0], eigenvalues, eigenvectors);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    for (int i = 0; i < N; ++i) {
        nan_or_inf += !gemmini_is_finite_f32(eigenvalues[i]);
    }
    for (int i = 0; i < N * N; ++i) {
        nan_or_inf += !gemmini_is_finite_f32(eigenvectors[i]);
    }

    /* Check A*V = V*diag(lambda) and V^T*V = I independently of Jacobi. */
    int mismatch = nan_or_inf;
    if (nan_or_inf == 0) {
        for (int k = 0; k < N; ++k) {
            for (int i = 0; i < N; ++i) {
                double lhs = 0.0;
                double dot = 0.0;
                for (int j = 0; j < N; ++j) {
                    lhs += (double)matrix[i][j] * eigenvectors[j * N + k];
                    dot += (double)eigenvectors[j * N + i] * eigenvectors[j * N + k];
                }
                double rhs = (double)eigenvalues[k] * eigenvectors[i * N + k];
                double orthogonality_err = dot - (i == k ? 1.0 : 0.0);
                mismatch += gemmini_check_f32((float)(lhs - rhs), 0.0f, 1e-4f,
                                               &max_err, &nan_or_inf);
                mismatch += gemmini_check_f32((float)orthogonality_err, 0.0f, 1e-4f,
                                               &max_err, &nan_or_inf);
            }
        }
    }
    return gemmini_emit_report("cw13_dgeev", "rocket_scalar",
                               "3x3 symmetric FP32 Jacobi eigensolver",
                               "row", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; FP64 eigenpair residuals and orthonormality");
}
