/* ============================================================================
 * File: cw03_l1_relu.c
 * Description:
 *     Elementwise signed int32 ReLU: y[i] = (x[i] > 0) ? x[i] : 0.
 *     n <= 0 writes nothing. Exact in-place (x == y) is valid.
 * Revision:
 *     r0p0: Add case-local integer C reference. 2026/09/15
 *     r0p1: Standalone clean C with INT32_MIN/INT32_MAX & n=64 selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void relu(const int32_t *x, int32_t *y, int n)
{
    int i;
    if (n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        y[i] = (x[i] > 0) ? x[i] : 0;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <limits.h>
#include <stdio.h>

int main(void)
{
    int32_t x[64], y[64];
    int i;
    int fail = 0;

    x[0] = INT32_MIN;
    x[1] = -1;
    x[2] = 0;
    x[3] = 1;
    x[4] = INT32_MAX;
    for (i = 5; i < 64; ++i) {
        x[i] = (i % 2 == 0) ? (i * 17) : (-i * 13);
    }

    relu(x, y, 64);
    for (i = 0; i < 64; ++i) {
        int32_t exp = (x[i] > 0) ? x[i] : 0;
        if (y[i] != exp) {
            fail = 1;
        }
    }
    {
        int32_t guard = -7;
        relu(x, &guard, 0);
        if (guard != -7) fail = 1;
    }

    printf("relu(int32, n=64): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
