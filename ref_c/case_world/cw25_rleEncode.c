/* ============================================================================
 * File: cw25_rleEncode.c
 * Description:
 *     1D run-length encoder in int32. Output layout: [value, count, ...].
 *     Each run length is capped at 255. Returns number of emitted pairs.
 * Revision:
 *     r0p0: Integer reference. 2026/10/04
 *     r0p1: Standalone clean C with long-run (>255) & empty selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

int32_t rleEncode(const int32_t *in, int32_t n, int32_t *out)
{
    int32_t i = 0;
    int32_t p = 0;
    if (n <= 0) {
        return 0;
    }
    while (i < n) {
        int32_t v = in[i];
        int32_t c = 1;
        while (i + c < n && in[i + c] == v && c < 255) {
            c++;
        }
        out[p++] = v;
        out[p++] = c;
        i += c;
    }
    return p / 2;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t in[8] = {-5, -5, -5, 0, 7, 7, -5, -5};
    const int32_t exp[8] = {-5, 3, 0, 1, 7, 2, -5, 2};
    int32_t out[16];
    int32_t big[260];
    int32_t pairs, i;
    int fail = 0;

    pairs = rleEncode(in, 8, out);
    if (pairs != 4) fail = 1;
    for (i = 0; i < 8; ++i) {
        if (out[i] != exp[i]) fail = 1;
    }

    /* Run longer than 255 must split into 255 + 5. */
    for (i = 0; i < 260; ++i) big[i] = 42;
    pairs = rleEncode(big, 260, out);
    if (!(pairs == 2 && out[0] == 42 && out[1] == 255 && out[2] == 42 && out[3] == 5)) {
        fail = 1;
    }
    if (rleEncode(in, 0, out) != 0) fail = 1;

    printf("rleEncode(int32, 3 cases): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
