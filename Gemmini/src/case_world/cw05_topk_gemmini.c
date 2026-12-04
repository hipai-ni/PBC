#include <stdint.h>

#include "gemmini_bench.h"

extern void topk(const int32_t *x, int32_t n, int32_t k, int32_t method,
                 int32_t *idx_out, int32_t *val_out);

enum { N = 10, K = 4 };

int main(void)
{
    static const int32_t input[N] = {-10, 5, INT32_MIN, 12, 5, 0, INT32_MAX, -3, 12, 8};
    static const int32_t expected_values[K] = {INT32_MAX, 12, 12, 8};
    static const int32_t expected_indices[K] = {6, 3, 8, 9};
    int32_t indices[K] = {-1, -1, -1, -1};
    int32_t values[K] = {0};

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    topk(input, N, K, 0, indices, values);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    for (int i = 0; i < K; ++i) {
        mismatch += indices[i] != expected_indices[i] || values[i] != expected_values[i];
        indices[i] = -1;
        values[i] = 0;
    }

    /* The heap contract leaves tie order open and still requires distinct valid indices. */
    topk(input, N, K, 1, indices, values);
    unsigned seen = 0;
    for (int i = 0; i < K; ++i) {
        const int32_t index = indices[i];
        if (index < 0 || index >= N) {
            ++mismatch;
            continue;
        }
        const unsigned index_bit = 1u << index;
        mismatch += (seen & index_bit) != 0 || values[i] != expected_values[i] || values[i] != input[index];
        seen |= index_bit;
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw05_topk", "rocket_scalar",
                               "INT32 TopK multipass (n=10, k=4)",
                               "item", N, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw05_topk.c on Rocket RV64GC");
}
