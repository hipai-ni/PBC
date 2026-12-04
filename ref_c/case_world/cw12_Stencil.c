/* ============================================================================
 * File: cw12_Stencil.c
 * Description:
 *     2D 5-point Jacobi stencil in FP32:
 *         out[i*w + j] = 0.2f * (c + n + s + e + w_nbr)
 *     Out-of-bounds neighbors clamp to the center cell c.
 *     h <= 0 or w <= 0 writes nothing.
 * Revision:
 *     r0p0: Integerized version. 2026/10/04
 *     r0p1: Restore native FP32 clean C with 6x6 and 8x8 non-degenerate selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void Stencil(const float *in, float *out, int h, int w)
{
    int i, j;
    if (h <= 0 || w <= 0) {
        return;
    }
    for (i = 0; i < h; ++i) {
        for (j = 0; j < w; ++j) {
            float c = in[i * w + j];
            float n = (i > 0) ? in[(i - 1) * w + j] : c;
            float s = (i < h - 1) ? in[(i + 1) * w + j] : c;
            float e = (j < w - 1) ? in[i * w + (j + 1)] : c;
            float ww = (j > 0) ? in[i * w + (j - 1)] : c;
            out[i * w + j] = 0.2f * (c + n + s + e + ww);
        }
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>

static int check_grid(int h, int w)
{
    float in[64];
    float out[64];
    int i, j;

    for (i = 0; i < h; ++i) {
        for (j = 0; j < w; ++j) {
            in[i * w + j] = (float)((i * 7 - j * 5 + 3) % 19) * 0.5f;
        }
    }
    Stencil(in, out, h, w);
    for (i = 0; i < h; ++i) {
        for (j = 0; j < w; ++j) {
            double c = in[i * w + j];
            double n = (i > 0) ? in[(i - 1) * w + j] : c;
            double s = (i < h - 1) ? in[(i + 1) * w + j] : c;
            double e = (j < w - 1) ? in[i * w + (j + 1)] : c;
            double ww = (j > 0) ? in[i * w + (j - 1)] : c;
            double ref = 0.2 * (c + n + s + e + ww);
            if (fabs((double)out[i * w + j] - ref) > 1e-5) {
                return 1;
            }
        }
    }
    return 0;
}

int main(void)
{
    int fail = 0;
    fail |= check_grid(6, 6);
    fail |= check_grid(8, 8);
    fail |= check_grid(1, 1);
    printf("Stencil(fp32, 6x6/8x8/1x1): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
