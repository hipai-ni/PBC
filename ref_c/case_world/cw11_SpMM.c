/* ============================================================================
 * File: cw11_SpMM.c
 * Description:
 *     CSR sparse matrix times dense matrix C = A * B in int32 (32-bit wrap mul/add).
 *     A is m x k in CSR; B is k x n row-major; C is m x n row-major.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean int32 wrap C with non-degenerate selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void SpMM(int32_t m, int32_t n, const int32_t *rowptr, const int32_t *colind,
          const int32_t *vals, const int32_t *B, int32_t *C)
{
    int32_t i, j, p;
    if (m <= 0 || n <= 0) {
        return;
    }
    for (i = 0; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            C[i * n + j] = 0;
        }
        for (p = rowptr[i]; p < rowptr[i + 1]; ++p) {
            int32_t col = colind[p];
            uint32_t a = (uint32_t)vals[p];
            for (j = 0; j < n; ++j) {
                uint32_t acc = (uint32_t)C[i * n + j];
                acc += a * (uint32_t)B[col * n + j];
                C[i * n + j] = (int32_t)acc;
            }
        }
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* A (3x4 CSR, row 1 empty) * B (4x3 dense) -> C (3x3). */
    const int32_t rowptr[4] = {0, 2, 2, 5};
    const int32_t colind[5] = {0, 3, 1, 2, 0};
    const int32_t vals[5] = {2, -3, 4, -1, 5};
    const int32_t B[12] = {
         1, -2,  3,
         4,  5, -6,
        -7,  8,  9,
         2, -1,  0
    };
    const int32_t exp[9] = {
        -4, -1,   6,
         0,  0,   0,
        28,  2, -18
    };
    int32_t C[9];
    int i;
    int fail = 0;

    SpMM(3, 3, rowptr, colind, vals, B, C);
    for (i = 0; i < 9; ++i) {
        if (C[i] != exp[i]) fail = 1;
    }

    printf("SpMM(int32, 3x4*4x3): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
