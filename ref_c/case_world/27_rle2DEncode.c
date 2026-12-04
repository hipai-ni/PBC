/* ============================================================================
 * File: 27_rle2DEncode.c
 * Description:
 *     Per-row 2D run-length encoder in int32.
 *     Row layout in out[]: [npairs, v0, c0, v1, c1, ...].
 *     Row width w must satisfy 0 <= w <= 32. Returns total words written, or -1 on overflow.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean C with multi-row & overflow selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

int32_t rle2DEncode(const int32_t *in, int32_t h, int32_t w, int32_t *out, int32_t out_cap)
{
    int32_t r;
    int32_t pos = 0;
    if (h <= 0 || w < 0 || w > 32 || out_cap < 0) {
        return (h <= 0) ? 0 : -1;
    }
    for (r = 0; r < h; ++r) {
        int32_t tmp[64];
        int32_t i = 0, p = 0;
        int32_t pairs, need;
        while (i < w) {
            int32_t v = in[r * w + i];
            int32_t c = 1;
            while (i + c < w && in[r * w + i + c] == v && c < 255) {
                c++;
            }
            if (p + 2 > 64) {
                return -1;
            }
            tmp[p++] = v;
            tmp[p++] = c;
            i += c;
        }
        pairs = p / 2;
        need = 1 + pairs * 2;
        if (pos + need > out_cap) {
            return -1;
        }
        out[pos++] = pairs;
        for (i = 0; i < pairs * 2; ++i) {
            out[pos++] = tmp[i];
        }
    }
    return pos;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t img[12] = {
        1, 1, 1, 2,
        3, 3, 3, 3,
       -1, 0, -1, 0
    };
    const int32_t exp[17] = {
        2, 1, 3, 2, 1,
        1, 3, 4,
        4, -1, 1, 0, 1, -1, 1, 0, 1
    };
    int32_t out[32];
    int32_t len, i;
    int fail = 0;

    len = rle2DEncode(img, 3, 4, out, 32);
    if (len != 17) fail = 1;
    for (i = 0; i < 17; ++i) {
        if (out[i] != exp[i]) fail = 1;
    }
    if (rle2DEncode(img, 3, 4, out, 10) != -1) fail = 1;

    printf("rle2DEncode(int32, 3x4): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
