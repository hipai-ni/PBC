#include <stdint.h>

#include "gemmini_bench.h"

extern void times_table(int32_t n, int32_t *table);

enum { N = 9, ITEMS = N * (N + 1) / 2 };

int main(void)
{
    static const int32_t expected[ITEMS] = {
        1,
        2, 4,
        3, 6, 9,
        4, 8, 12, 16,
        5, 10, 15, 20, 25,
        6, 12, 18, 24, 30, 36,
        7, 14, 21, 28, 35, 42, 49,
        8, 16, 24, 32, 40, 48, 56, 64,
        9, 18, 27, 36, 45, 54, 63, 72, 81
    };
    int32_t output[ITEMS] = {0};

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    times_table(N, output);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    for (int i = 0; i < ITEMS; ++i) {
        mismatch += output[i] != expected[i];
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw02_times_table", "rocket_scalar",
                               "INT32 triangular multiplication table (n=9)",
                               "item", N * (N + 1) / 2, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw02_l1_times_table.c on Rocket RV64GC");
}
