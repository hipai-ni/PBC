#include "gemmini_bench.h"

extern int32_t nn_topk(const int32_t *px, const int32_t *py, int32_t n,
                      int32_t qx, int32_t qy, int32_t k, int32_t *out_idx);

int main(void)
{
    enum { N = 19, K = 5 };
    static const int32_t px[N] = {10, 3, 1, 7, 2, 5, 0, 8, 4, 9, 6, 11, 12, 13, 14, 15, 16, 17, 18};
    static const int32_t py[N] = {0};
    /* Along the nonnegative x axis, squared distance has the same order as x. */
    static const int32_t expected[K] = {6, 2, 4, 1, 8};
    int32_t output[K + 1] = {-1, -1, -1, -1, -1, -1};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t count = nn_topk(px, py, N, 0, 0, K, output);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = (count != K) + (output[K] != -1);
    for (int i = 0; i < K; ++i)
        mismatch += output[i] != expected[i];

    return gemmini_emit_report("cw37_NearestNeigh", "rocket_scalar", "19 int32 2D points, top 5",
                               "point", N, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct nn_topk call; exact ranked indices and returned count");
}
