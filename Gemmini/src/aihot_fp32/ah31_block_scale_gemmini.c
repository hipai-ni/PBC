/* 同源链接 ref_c/aihot_fp32/ah31_block_scale.c (-Dmain=aihot_orig_main_ah31) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void block_scale_i(const int32_t *x, int n, int32_t *scale, int32_t *y);

static int32_t X_i32[4] = {1, 6, 3, 2};
static int32_t Y_i32[4];
static int32_t SCALE_out = 0;

int main(void)
{
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    block_scale_i(X_i32, 4, &SCALE_out, Y_i32);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    if (SCALE_out != 2 || Y_i32[0] != 0x10000000 || Y_i32[1] != 0x60000000 ||
        Y_i32[2] != 0x30000000 || Y_i32[3] != 0x20000000) mismatch++;
    return gemmini_emit_report("ah31_block_scale", "rocket_scalar", "N=4 INT32 block_scale (integer contract)",
                               "item", 4, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah31_block_scale.c on Rocket RV64GC");
}
