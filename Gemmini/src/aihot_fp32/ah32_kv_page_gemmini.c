/* 同源链接 ref_c/aihot_fp32/ah32_kv_page.c (-Dstatic= -Dmain=aihot_orig_main_ah32) */
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

extern uint32_t prmt_b32(uint32_t in0, uint32_t in1, uint32_t ctl);
extern int popc_u(uint32_t v);

enum { N_REP = 16 };
static uint32_t WORDS_in[N_REP];
static uint32_t MASKS_in[N_REP];
static uint32_t WORDS_out[N_REP];
static int POPC_out[N_REP];

int main(void)
{
    int i, mismatch = 0;
    uint64_t t0, t1, i0, i1;
    for (i = 0; i < N_REP; ++i) {
        WORDS_in[i] = 0x01020304u;
        MASKS_in[i] = 0x000000a5u;
    }
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
    for (i = 0; i < N_REP; ++i) {
        WORDS_out[i] = prmt_b32(WORDS_in[i], 0u, 0x0123u);
        POPC_out[i] = popc_u(MASKS_in[i]);
    }
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    for (i = 0; i < N_REP; ++i) {
        if (WORDS_out[i] != 0x04030201u || POPC_out[i] != 4) mismatch++;
    }
    return gemmini_emit_report("ah32_kv_page", "rocket_scalar", "16-item INT32 PRMT+POPC KV page intake (integer contract)",
                               "item", N_REP, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, 0, 0u,
                               "same-source ref_c/aihot_fp32/ah32_kv_page.c on Rocket RV64GC");
}
