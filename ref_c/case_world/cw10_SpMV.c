/* ============================================================================
 * File: cw10_SpMV.c
 * Description:
 *     CSR sparse matrix-vector multiply y = A * x in int32 (32-bit wrap mul/add).
 *     nrows <= 0 writes nothing. Empty rows (rowptr[i] == rowptr[i+1]) output 0.
 * Revision:
 *     r0p0: Integer reference with int64 sat32. 2026/10/04
 *     r0p1: Standalone clean int32 wrap C with multi-row/empty-row selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void SpMV(int32_t nrows, const int32_t *rowptr, const int32_t *colind,
          const int32_t *vals, const int32_t *x, int32_t *y)
{
    int32_t i, k;
    if (nrows <= 0) {
        return;
    }
    for (i = 0; i < nrows; ++i) {
        uint32_t sum = 0;
        for (k = rowptr[i]; k < rowptr[i + 1]; ++k) {
            sum += (uint32_t)vals[k] * (uint32_t)x[colind[k]];
        }
        y[i] = (int32_t)sum;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* 4x5 sparse matrix including empty row 2 and negative entries/out-of-order columns. */
    const int32_t rowptr[5] = {0, 3, 5, 5, 8};
    const int32_t colind[8] = {4, 0, 2, 1, 3, 2, 0, 4};
    const int32_t vals[8] = {-2, 3, 5, -4, 6, 7, -1, 2};
    const int32_t x[5] = {10, -3, 4, 2, -5};
    const int32_t exp[4] = {60, 24, 0, 8};
    int32_t y[4];
    int i;
    int fail = 0;

    SpMV(4, rowptr, colind, vals, x, y);
    for (i = 0; i < 4; ++i) {
        if (y[i] != exp[i]) fail = 1;
    }

    printf("SpMV(int32, 4x5 CSR): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
