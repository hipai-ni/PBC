#include "gemmini_bench.h"

extern int32_t rle2DEncode(const int32_t *in, int32_t h, int32_t w, int32_t *out, int32_t out_cap);

int main(void)
{
    enum { HEIGHT = 3, WIDTH = 4, CAPACITY = 32 };
    static const int32_t input[HEIGHT * WIDTH] = {1, 1, 1, 2, 3, 3, 3, 3, -1, 0, -1, 0};
    static const int32_t expected[] = {2, 1, 3, 2, 1, 1, 3, 4, 4, -1, 1, 0, 1, -1, 1, 0, 1};
    enum { EXPECTED_WORDS = sizeof(expected) / sizeof(expected[0]) };
    int32_t output[CAPACITY];
    for (int i = 0; i < CAPACITY; ++i)
        output[i] = INT32_MAX;

    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t words = rle2DEncode(input, HEIGHT, WIDTH, output, CAPACITY);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = words != EXPECTED_WORDS;
    for (int i = 0; i < EXPECTED_WORDS; ++i)
        mismatch += output[i] != expected[i];
    for (int i = EXPECTED_WORDS; i < CAPACITY; ++i)
        mismatch += output[i] != INT32_MAX;

    return gemmini_emit_report("cw27_rle2DEncode", "rocket_scalar", "3x4 int32 image, output capacity 32 words",
                               "pixel", HEIGHT * WIDTH, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct rle2DEncode call; exact row headers and run pairs");
}
