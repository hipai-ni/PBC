/* 同源链接 ref_c/aihot_fp32/ah21_turboquant.c (-Dmain=aihot_orig_main_ah21) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void turboquant_i(const int32_t *in, int32_t *out, int n, int d, int levels, uint32_t seed);

static int32_t IN_i32[2] = {2, 6};
static int32_t OUT_i32[2];

int main(void)
{
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;
    OUT_i32[0] = 0; OUT_i32[1] = 0;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    turboquant_i(IN_i32, OUT_i32, 1, 2, 4, 1u);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    if (OUT_i32[0] != -2 || OUT_i32[1] != 4) mismatch++;
    return gemmini_emit_report("ah21_turboquant", "rocket_scalar", "1x2 INT32 TurboQuant (integer placeholder contract)",
                               "item", 2, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah21_turboquant.c on Rocket RV64GC");
}
