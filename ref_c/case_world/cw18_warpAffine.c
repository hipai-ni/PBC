/* ============================================================================
 * File: cw18_warpAffine.c
 * Description:
 *     2D affine warp with bilinear interpolation in FP32.
 *     M[6] is row-major 2x3 mapping dst (x, y) -> src (xs, ys).
 *     Samples outside [0, src_w - 1) x [0, src_h - 1) output 0.0f.
 * Revision:
 *     r0p0: Integer nearest-neighbor version without selftest. 2026/10/04
 *     r0p1: Restore native FP32 bilinear clean C with selftest. 2026/11/26
 * ============================================================================ */

#include <math.h>

void warpAffine(const float *src, int src_h, int src_w,
                float *dst, int dst_h, int dst_w, const float M[6])
{
    int y, x;
    if (src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0) {
        return;
    }
    for (y = 0; y < dst_h; ++y) {
        for (x = 0; x < dst_w; ++x) {
            float xs = M[0] * (float)x + M[1] * (float)y + M[2];
            float ys = M[3] * (float)x + M[4] * (float)y + M[5];
            int x0 = (int)floorf(xs);
            int y0 = (int)floorf(ys);
            float dx = xs - (float)x0;
            float dy = ys - (float)y0;
            float v = 0.0f;
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < src_w && y0 + 1 < src_h) {
                float v00 = src[y0 * src_w + x0];
                float v01 = src[y0 * src_w + (x0 + 1)];
                float v10 = src[(y0 + 1) * src_w + x0];
                float v11 = src[(y0 + 1) * src_w + (x0 + 1)];
                v = (1.0f - dx) * (1.0f - dy) * v00
                  + dx * (1.0f - dy) * v01
                  + (1.0f - dx) * dy * v10
                  + dx * dy * v11;
            }
            dst[y * dst_w + x] = v;
        }
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* Linear ramp src(x, y) = 2*x + 10*y so bilinear interpolation is exact in-bounds. */
    float src[16];
    float dst[16];
    const float M[6] = {1.0f, 0.0f, 0.5f, 0.0f, 1.0f, 0.25f};
    int y, x;
    int fail = 0;

    for (y = 0; y < 4; ++y) {
        for (x = 0; x < 4; ++x) {
            src[y * 4 + x] = 2.0f * (float)x + 10.0f * (float)y;
        }
    }
    warpAffine(src, 4, 4, dst, 4, 4, M);

    for (y = 0; y < 4; ++y) {
        for (x = 0; x < 4; ++x) {
            float xs = (float)x + 0.5f;
            float ys = (float)y + 0.25f;
            float exp = (x < 3 && y < 3) ? (2.0f * xs + 10.0f * ys) : 0.0f;
            if (fabsf(dst[y * 4 + x] - exp) > 1e-5f) {
                fail = 1;
            }
        }
    }

    printf("warpAffine(fp32 bilinear, 4x4): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
