/* ============================================================================
 * File: cw01_NarcissusNumber.c
 * Description:
 *     Find all 3-digit Armstrong (narcissistic) numbers in [100, 999] using int32.
 *     Writes up to out_cap matches into out[] and returns total match count.
 * Revision:
 *     r0p0: Integer reference. 2026/10/04
 *     r0p1: Standalone clean C without private headers. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

int32_t NarcissusNumber(int32_t *out, int32_t out_cap)
{
    int32_t count = 0;
    int32_t i, j, k;

    for (i = 1; i <= 9; ++i) {
        for (j = 0; j <= 9; ++j) {
            for (k = 0; k <= 9; ++k) {
                int32_t n = i * 100 + j * 10 + k;
                int32_t s = i * i * i + j * j * j + k * k * k;
                if (s == n) {
                    if (out && count < out_cap) {
                        out[count] = n;
                    }
                    count++;
                }
            }
        }
    }
    return count;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    int32_t nar[8];
    int32_t trunc[2] = {-1, -1};
    int32_t ncount;
    int fail = 0;

    ncount = NarcissusNumber(nar, 8);
    if (!(ncount == 4 && nar[0] == 153 && nar[1] == 370 && nar[2] == 371 && nar[3] == 407)) {
        fail = 1;
    }
    if (NarcissusNumber(trunc, 2) != 4 || trunc[0] != 153 || trunc[1] != 370) {
        fail = 1;
    }

    printf("NarcissusNumber(int32): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
