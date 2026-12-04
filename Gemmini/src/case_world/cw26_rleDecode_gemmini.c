#include "gemmini_bench.h"

extern int32_t rleDecode(const int32_t *in, int32_t pairs, int32_t *out, int32_t out_cap);

int main(void)
{
    enum { PAIRS = 8, CAPACITY = 12 };
    static const int32_t input[2 * PAIRS] = {
        -5, 3, 99, 0, 42, -2, 0, 1, 7, 4, INT32_MIN, 2, 11, 5, 27, 1,
    };
    static const int32_t expected[CAPACITY] = {-5, -5, -5, 0, 7, 7, 7, 7, INT32_MIN, INT32_MIN, 11, 11};
    int32_t output[CAPACITY + 1] = {[CAPACITY] = INT32_MAX};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t words = rleDecode(input, PAIRS, output, CAPACITY);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = (words != CAPACITY) + (output[CAPACITY] != INT32_MAX);
    for (int i = 0; i < CAPACITY; ++i)
        mismatch += output[i] != expected[i];

    return gemmini_emit_report("cw26_rleDecode", "rocket_scalar", "8 int32 run pairs, output capped at 12 words",
                               "word", CAPACITY, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct rleDecode call; zero/negative lengths, truncated output, cap guard");
}
