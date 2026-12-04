#include "gemmini_bench.h"

extern void bpc_dbx_planes(const int32_t *x, int32_t n, int32_t nplane, uint32_t *dbx_out);

int main(void)
{
    enum { WORDS = 4, PLANES = 4 };
    static const int32_t input[WORDS] = {8, 9, 10, 11};
    /* Deltas 8,1,1,1 transpose to raw planes 14,0,0,1 (low to high). */
    static const uint32_t expected[PLANES] = {14u, 0u, 1u, 1u};
    uint32_t output[PLANES] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    bpc_dbx_planes(input, WORDS, PLANES, output);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = 0;
    for (int i = 0; i < PLANES; ++i)
        mismatch += output[i] != expected[i];

    return gemmini_emit_report("cw35_bitplane_compression", "rocket_scalar", "4 int32 words, 4 DBX planes",
                               "plane", PLANES, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct bpc_dbx_planes call; exact delta, packing and adjacent-plane XOR output");
}
