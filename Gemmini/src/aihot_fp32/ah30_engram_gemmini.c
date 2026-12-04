/* 同源链接 ref_c/aihot_fp32/ah30_engram.c (-Dmain=aihot_orig_main_ah30) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern void engram_i(const int32_t *hash_ids, const int32_t *emb, const int32_t *hidden,
                     int32_t *out, int b, int l, int vocab, int d);

static int32_t hash_a[1] = {1}, emb_a[2] = {9, 2}, hid_a[1] = {0}, out_a[1];
static int32_t hash_b[1] = {0}, emb_b[1] = {-4}, hid_b[1] = {2}, out_b[1];
static int32_t hash_c[1] = {11}, emb_c[3] = {0, 0, 5}, hid_c[1] = {0}, out_c[1];

int main(void)
{
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    engram_i(hash_a, emb_a, hid_a, out_a, 1, 1, 2, 1);
    engram_i(hash_b, emb_b, hid_b, out_b, 1, 1, 1, 1);
    engram_i(hash_c, emb_c, hid_c, out_c, 1, 1, 3, 1);
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    if (out_a[0] != 1 || out_b[0] != 1 || out_c[0] != 2) mismatch++;
    return gemmini_emit_report("ah30_engram", "rocket_scalar", "3-item INT32 Engram lookup gate (integer placeholder contract)",
                               "item", 3, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah30_engram.c on Rocket RV64GC");
}
