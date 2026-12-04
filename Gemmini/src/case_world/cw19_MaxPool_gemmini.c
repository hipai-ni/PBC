#include "gemmini_bench.h"

extern void MaxPool(const int32_t *x, int32_t n, int32_t ksize, int32_t stride,
                    int32_t *y, int32_t *out_n);

enum { N = 16, K = 2, STRIDE = 2, OUT = 8, GUARD = 0x5aa55aa5 };
static const int32_t input[N] = {
    INT32_MIN, -3, 11, -7, -8, -8, INT32_MAX, -9,
    0, -1, -21, -32, 4, 7, -2, 13,
};
static const int32_t expected[OUT] = {-3, 11, -8, INT32_MAX, 0, -21, 7, 13};

int main(void)
{
    int32_t output[N + 2];
    int32_t count = -1;
    for (int i = 0; i < N + 2; ++i) {
        output[i] = GUARD;
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    MaxPool(input, N, K, STRIDE, output + 1, &count);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    int mismatch = count != OUT;
    mismatch += output[0] != GUARD;
    for (int i = 0; i < OUT; ++i) {
        mismatch += output[i + 1] != expected[i];
    }
    for (int i = OUT + 1; i < N + 2; ++i) {
        mismatch += output[i] != GUARD;
    }
    return gemmini_emit_report("cw19_MaxPool", "rocket_scalar",
                               "N=16 INT32 max pool, K=2 stride=2",
                               "item", N, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "default CaseWorld frame; signed maxima, output count and guards");
}
