#include "gemmini_bench.h"

extern int32_t rleEncode(const int32_t *in, int32_t n, int32_t *out);

int main(void)
{
    /* Default CaseWorld frame repeats the original eight-word fixture. */
    static const int32_t input[] = {
        -5, -5, -5, 0, 7, 7, -5, -5, -5, -5, -5, 0, 7, 7, -5, -5,
        -5, -5, -5, 0, 7, 7, -5, -5, -5, -5, -5, 0, 7, 7, -5, -5,
    };
    static const int32_t expected[] = {
        -5, 3, 0, 1, 7, 2, -5, 5, 0, 1, 7, 2, -5, 5,
        0, 1, 7, 2, -5, 5, 0, 1, 7, 2, -5, 2,
    };
    enum { N = sizeof(input) / sizeof(input[0]), PAIRS = sizeof(expected) / sizeof(expected[0]) / 2 };
    int32_t output[2 * N] = {0};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t pairs = rleEncode(input, N, output);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = pairs != PAIRS;
    for (int i = 0; i < 2 * PAIRS; ++i)
        mismatch += output[i] != expected[i];

    return gemmini_emit_report("cw25_rleEncode", "rocket_scalar", "32 int32 words, 13 run pairs",
                               "word", N, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct rleEncode call; exact run values and lengths");
}
