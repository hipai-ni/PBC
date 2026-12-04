#include <stdint.h>

#include "gemmini_bench.h"

extern int32_t NarcissusNumber(int32_t *out, int32_t out_cap);

int main(void)
{
    static const int32_t expected[] = {153, 370, 371, 407, -1, -1, -1, -1};
    int32_t output[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    const int32_t count = NarcissusNumber(output, 8);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = count != 4;
    for (int i = 0; i < 8; ++i) {
        mismatch += output[i] != expected[i];
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw01_narcissus_number", "rocket_scalar",
                               "INT32 Armstrong numbers (100..999, cap=8)",
                               "candidate", 900, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw01_NarcissusNumber.c on Rocket RV64GC");
}
