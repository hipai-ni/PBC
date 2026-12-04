#include "gemmini_bench.h"

extern void warpAffine(const float *src, int src_h, int src_w,
                       float *dst, int dst_h, int dst_w, const float matrix[6]);

enum { H = 4, W = 4, N = H * W };
static const float matrix[6] = {1.0f, 0.0f, 0.5f, 0.0f, 1.0f, 0.25f};
static float src[N], dst[N];
/* Bilinear interpolation preserves the affine source ramp 2*x + 10*y. */
static const float expected[N] = {
    3.5f,  5.5f,  7.5f,  0.0f,
    13.5f, 15.5f, 17.5f, 0.0f,
    23.5f, 25.5f, 27.5f, 0.0f,
    0.0f,  0.0f,  0.0f,  0.0f,
};

int main(void)
{
    for (int i = 0; i < N; ++i) {
        src[i] = (float)(2 * (i % W) + 10 * (i / W));
        dst[i] = gemmini_u32_to_f32(0x7fc00000u);
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    warpAffine(src, H, W, dst, H, W, matrix);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    float max_err = 0.0f;
    int nan_or_inf = 0;
    int mismatch = 0;
    for (int i = 0; i < N; ++i) {
        mismatch += gemmini_check_f32(dst[i], expected[i], 1e-5f, &max_err, &nan_or_inf);
    }
    return gemmini_emit_report("cw18_warpAffine", "rocket_scalar",
                               "4x4 to 4x4 FP32 bilinear affine warp",
                               "pixel", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "default CaseWorld frame; affine ramp and zero border");
}
