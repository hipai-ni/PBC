#include "gemmini_bench.h"

extern void SearchTopK(const int32_t *scores, int32_t rows, int32_t cols, int32_t k,
                       int32_t *indices, int32_t *values);

enum { ROWS = 2, COLS = 6, K = 3, OUT = ROWS * K, GUARD = 0x5aa55aa5 };
static const int32_t scores[ROWS * COLS] = {
    -5, 10, 10, -2, 7, 3,
    INT32_MIN, -100, -1, -1, -50, -2,
};
static const int32_t expected_indices[OUT] = {1, 2, 4, 2, 3, 5};
static const int32_t expected_values[OUT] = {10, 10, 7, -1, -1, -2};

int main(void)
{
    int32_t indices[OUT + 2];
    int32_t values[OUT + 2];
    for (int i = 0; i < OUT + 2; ++i) {
        indices[i] = GUARD;
        values[i] = GUARD;
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    SearchTopK(scores, ROWS, COLS, K, indices + 1, values + 1);
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();

    int mismatch = (indices[0] != GUARD) + (indices[OUT + 1] != GUARD);
    mismatch += (values[0] != GUARD) + (values[OUT + 1] != GUARD);
    for (int i = 0; i < OUT; ++i) {
        mismatch += indices[i + 1] != expected_indices[i];
        mismatch += values[i + 1] != expected_values[i];
    }
    return gemmini_emit_report("cw23_SearchTopK", "rocket_scalar",
                               "2x6 INT32 row-wise top-3",
                               "item", ROWS * COLS, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "default CaseWorld frame; both outputs, lower-index ties and guards");
}
