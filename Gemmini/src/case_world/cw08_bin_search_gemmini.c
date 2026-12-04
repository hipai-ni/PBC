#include <stdint.h>

#include "gemmini_bench.h"

extern int32_t BinSearch(const int32_t *a, int32_t n, int32_t key);

enum { N = 16, QUERIES = 4 };

int main(void)
{
    static const int32_t input[N] = {
        INT32_MIN, -100, -15, -3, 0, 1, 3, 5,
        7, 9, 11, 13, 15, 42, 1000, INT32_MAX
    };
    static const int32_t keys[QUERIES] = {5, 13, 8, 2000};
    static const int32_t expected[QUERIES] = {7, 11, -1, -1};
    int32_t indices[QUERIES];

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    for (int i = 0; i < QUERIES; ++i) {
        indices[i] = BinSearch(input, N, keys[i]);
    }
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    for (int i = 0; i < QUERIES; ++i) {
        mismatch += indices[i] != expected[i];
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw08_bin_search", "rocket_scalar",
                               "INT32 binary search (n=16, 4 queries)",
                               "query", QUERIES, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw08_l1_BinSearch.c on Rocket RV64GC");
}
