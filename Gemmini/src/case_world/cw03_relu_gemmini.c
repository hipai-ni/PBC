#include <stdint.h>

#include "gemmini_bench.h"

extern void relu(const int32_t *x, int32_t *y, int n);

enum { N = 64 };

int main(void)
{
    static const int32_t expected_prefix[] = {0, 0, 0, 1, INT32_MAX};
    int32_t input[N] = {INT32_MIN, -1, 0, 1, INT32_MAX};
    int32_t output[N];

    for (int i = 5; i < N; ++i) {
        input[i] = i % 2 == 0 ? i * 17 : -i * 13;
    }
    for (int i = 0; i < N; ++i) {
        output[i] = -1;
    }

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    relu(input, output, N);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    for (int i = 0; i < N; ++i) {
        const int32_t expected = i < 5 ? expected_prefix[i] : (i % 2 == 0 ? i * 17 : 0);
        mismatch += output[i] != expected;
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw03_relu", "rocket_scalar",
                               "INT32 ReLU (n=64)",
                               "item", N, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw03_l1_relu.c on Rocket RV64GC");
}
