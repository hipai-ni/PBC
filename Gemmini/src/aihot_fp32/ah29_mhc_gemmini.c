/* 同源链接 ref_c/aihot_fp32/ah29_mhc.c (-Dmain=aihot_orig_main_ah29) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void mhc_i(const int32_t *x, int32_t *y, const int32_t *logits, int d);

static int32_t X_i32[8] = {1, 1, 1, 1, 3, 3, 3, 3};
static int32_t L_i32[4] = {1, -2, 3, -1};
static int32_t Y_i32[8];

int main(void)
{
    int i, mismatch = 0;
    uint64_t t0, t1, i0, i1;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    mhc_i(X_i32, Y_i32, L_i32, 4);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < 4; ++i) {
        if (Y_i32[i] != 3 || Y_i32[4 + i] != 1) mismatch++;
    }
    return gemmini_emit_report("ah29_mhc", "rocket_scalar", "2x4 INT32 mHC Sinkhorn (integer placeholder contract)",
                               "item", 8, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah29_mhc.c on Rocket RV64GC");
}
