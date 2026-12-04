/* ============================================================================
 * File: cw20_MaxPool2D.c
 * Description:
 *     2D max pooling in signed int32.
 *     ksize <= 0, stride <= 0, h < ksize, or w < ksize sets *oh = *ow = 0.
 * Revision:
 *     r0p0: Integer reference with 2x2 single-window selftest. 2026/10/04
 *     r0p1: Standalone clean int32 C with multi-window 5x5 & extreme selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void MaxPool2D(const int32_t *x, int32_t h, int32_t w, int32_t ksize, int32_t stride,
               int32_t *y, int32_t *oh, int32_t *ow)
{
    int32_t i, j, ki, kj, r, c;
    int32_t out_h, out_w;

    if (ksize <= 0 || stride <= 0 || h < ksize || w < ksize) {
        *oh = 0;
        *ow = 0;
        return;
    }
    out_h = (h - ksize) / stride + 1;
    out_w = (w - ksize) / stride + 1;
    *oh = out_h;
    *ow = out_w;
    for (r = 0, i = 0; i <= h - ksize; i += stride, ++r) {
        for (c = 0, j = 0; j <= w - ksize; j += stride, ++c) {
            int32_t mx = x[i * w + j];
            for (ki = 0; ki < ksize; ++ki) {
                for (kj = 0; kj < ksize; ++kj) {
                    int32_t v = x[(i + ki) * w + (j + kj)];
                    if (v > mx) {
                        mx = v;
                    }
                }
            }
            y[r * out_w + c] = mx;
        }
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <limits.h>
#include <stdio.h>

int main(void)
{
    /* 5x5 input with ksize=2, stride=2 -> 2x2 output (trailing row/col ignored). */
    const int32_t x[25] = {
        INT32_MIN, -5,   3,  -1, 99,
              -10, -2,   7,   4, 99,
                0, 11, -12,  -8, 99,
               -3,  6,  -9, INT32_MAX, 99,
               99, 99,  99,  99, 99
    };
    const int32_t exp[4] = {-2, 7, 11, INT32_MAX};
    int32_t y[4], oh = -1, ow = -1;
    int i;
    int fail = 0;

    MaxPool2D(x, 5, 5, 2, 2, y, &oh, &ow);
    if (oh != 2 || ow != 2) fail = 1;
    for (i = 0; i < 4; ++i) {
        if (y[i] != exp[i]) fail = 1;
    }
    MaxPool2D(x, 1, 5, 2, 1, y, &oh, &ow);
    if (oh != 0 || ow != 0) fail = 1;

    printf("MaxPool2D(int32, 5x5->2x2): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
