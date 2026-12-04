#include "gemmini_bench.h"

extern void MaxPool2D(const int32_t *x, int32_t h, int32_t w, int32_t ksize,
                      int32_t stride, int32_t *y, int32_t *out_h, int32_t *out_w);

enum { H = 5, W = 5, K = 2, STRIDE = 2, OUT = 4, GUARD = 0x5aa55aa5 };
static const int32_t input[H * W] = {
    INT32_MIN, -5, 3, -1, INT32_MAX,
    -10, -2, 7, 4, INT32_MAX,
    0, 11, -12, -8, INT32_MAX,
    -3, 6, -9, INT32_MAX, INT32_MAX,
    INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX,
};
static const int32_t expected[OUT] = {-2, 7, 11, INT32_MAX};

int main(void)
{
    int32_t output[H * W + 2];
    int32_t out_h = -1;
    int32_t out_w = -1;
    for (int i = 0; i < H * W + 2; ++i) {
        output[i] = GUARD;
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    MaxPool2D(input, H, W, K, STRIDE, output + 1, &out_h, &out_w);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    int mismatch = (out_h != 2) + (out_w != 2) + (output[0] != GUARD);
    for (int i = 0; i < OUT; ++i) {
        mismatch += output[i + 1] != expected[i];
    }
    for (int i = OUT + 1; i < H * W + 2; ++i) {
        mismatch += output[i] != GUARD;
    }
    return gemmini_emit_report("cw20_MaxPool2D", "rocket_scalar",
                               "5x5 to 2x2 INT32 max pool, K=2 stride=2",
                               "window", OUT, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "default CaseWorld frame; four complete windows, shape and guards");
}
