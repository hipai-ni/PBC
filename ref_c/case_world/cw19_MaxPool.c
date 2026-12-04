/* ============================================================================
 * File: cw19_MaxPool.c
 * Description:
 *     1D max pooling in signed int32.
 *     Only complete windows [i, i + ksize) with i = 0, stride, ... are emitted.
 *     ksize <= 0, stride <= 0, or n < ksize sets *out_n = 0 and writes no output.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean int32 C with extreme/overlap/empty selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void MaxPool(const int32_t *x, int32_t n, int32_t ksize, int32_t stride,
             int32_t *y, int32_t *out_n)
{
    int32_t i, j, m = 0;
    *out_n = 0;
    if (ksize <= 0 || stride <= 0 || n < ksize) {
        return;
    }
    for (i = 0; i <= n - ksize; i += stride) {
        int32_t mx = x[i];
        for (j = 1; j < ksize; ++j) {
            if (x[i + j] > mx) {
                mx = x[i + j];
            }
        }
        y[m++] = mx;
    }
    *out_n = m;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <limits.h>
#include <stdio.h>

int main(void)
{
    const int32_t x0[16] = {
        INT32_MIN, -3, 11, -7, -8, -8, INT32_MAX, -9,
        0, -1, -21, -32, 4, 7, -2, 13
    };
    const int32_t exp0[8] = {-3, 11, -8, INT32_MAX, 0, -21, 7, 13};
    const int32_t x1[18] = {
        -4, -2, -9, 12, 12, -7, INT32_MIN, -1, -5,
        -2, -11, 6, -9, 5, 1, -3, 3, INT32_MAX
    };
    const int32_t exp1[8] = {-2, 12, 12, -1, -2, 6, 5, 3};
    int32_t y[16];
    int32_t m = -1;
    int i;
    int fail = 0;

    MaxPool(x0, 16, 2, 2, y, &m);
    if (m != 8) fail = 1;
    for (i = 0; i < 8; ++i) {
        if (y[i] != exp0[i]) fail = 1;
    }

    /* Overlapping k=3, stride=2 with incomplete trailing element. */
    MaxPool(x1, 18, 3, 2, y, &m);
    if (m != 8) fail = 1;
    for (i = 0; i < 8; ++i) {
        if (y[i] != exp1[i]) fail = 1;
    }

    /* Empty/invalid window cases. */
    MaxPool(x0, 2, 3, 1, y, &m); if (m != 0) fail = 1;
    MaxPool(x0, 4, 0, 1, y, &m); if (m != 0) fail = 1;
    MaxPool(x0, 4, 2, 0, y, &m); if (m != 0) fail = 1;

    printf("MaxPool(int32, 5 cases): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
