/* ============================================================================
 * File: cw30_fir_lowpass.c
 * Description:
 *     1D causal FIR filter in int32 (32-bit wrap mul/add):
 *         y[i] = sum_{k=0, i-k>=0}^{taps-1} b[k] * x[i - k]
 *     n <= 0 writes nothing. taps <= 0 writes all zeros.
 * Revision:
 *     r0p0: Integer reference with int64 sat32 and n=3/taps=2 selftest. 2026/10/04
 *     r0p1: Standalone clean int32 wrap C with n=16/taps=4 selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void fir_lowpass(const int32_t *x, int32_t n, const int32_t *b, int32_t taps, int32_t *y)
{
    int32_t i, k;
    if (n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        uint32_t s = 0;
        for (k = 0; k < taps; ++k) {
            int32_t idx = i - k;
            if (idx >= 0) {
                s += (uint32_t)b[k] * (uint32_t)x[idx];
            }
        }
        y[i] = (int32_t)s;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t x[16] = {2, -3, 4, 1, -5, 6, 0, -2, 7, 3, -1, 8, -4, 5, 2, -6};
    const int32_t b[4] = {1, 2, -3, 4};
    int32_t y[16];
    int32_t i, k;
    int fail = 0;

    fir_lowpass(x, 16, b, 4, y);
    for (i = 0; i < 16; ++i) {
        int32_t exp = 0;
        for (k = 0; k < 4; ++k) {
            if (i - k >= 0) {
                exp += b[k] * x[i - k];
            }
        }
        if (y[i] != exp) fail = 1;
    }
    if (y[0] != 2 || y[1] != 1 || y[2] != -8 || y[3] != 26) fail = 1;

    printf("fir_lowpass(int32, n=16 taps=4): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
