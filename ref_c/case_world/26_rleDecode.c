/* ============================================================================
 * File: 26_rleDecode.c
 * Description:
 *     1D run-length decoder in int32. Input layout: [value, count, ...].
 *     Writes at most out_cap words and returns total decoded word count.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean C with truncation & zero-count selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

int32_t rleDecode(const int32_t *in, int32_t pairs, int32_t *out, int32_t out_cap)
{
    int32_t p, i;
    int32_t o = 0;
    if (pairs <= 0 || out_cap <= 0) {
        return 0;
    }
    for (p = 0; p < pairs; ++p) {
        int32_t v = in[2 * p];
        int32_t c = in[2 * p + 1];
        for (i = 0; i < c && o < out_cap; ++i) {
            out[o++] = v;
        }
    }
    return o;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t enc[8] = {-5, 3, 99, 0, 0, 1, 7, 2};
    const int32_t exp[6] = {-5, -5, -5, 0, 7, 7};
    int32_t out[8];
    int32_t n, i;
    int fail = 0;

    n = rleDecode(enc, 4, out, 8);
    if (n != 6) fail = 1;
    for (i = 0; i < 6; ++i) {
        if (out[i] != exp[i]) fail = 1;
    }

    /* Capacity truncation test. */
    n = rleDecode(enc, 4, out, 4);
    if (!(n == 4 && out[0] == -5 && out[1] == -5 && out[2] == -5 && out[3] == 0)) {
        fail = 1;
    }
    if (rleDecode(enc, 0, out, 8) != 0) fail = 1;

    printf("rleDecode(int32, 3 cases): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
