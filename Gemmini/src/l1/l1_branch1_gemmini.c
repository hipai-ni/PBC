/*
 * l1_branch1_gemmini.c
 * 同源链接 ref_c/l1/l1_branch1.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验左移截断与无符号饱和分支语义。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern void l1_branch1(uint32_t *a, int len, uint32_t shift, uint32_t t, uint32_t sat);

enum { N = 32 };
static uint32_t values_buf[N];
static uint32_t edge_buf[6];

int main(void)
{
    static const uint32_t edge_init[6] = {0x80000000u, 0x40000000u, 0xffffffffu, 0u, 256u, 257u};
    static const uint32_t edge_exp[6] = {0u, 0x5555ffffu, 0x5555ffffu, 0u, 512u, 0x5555ffffu};
    int i;
    int mismatch = 0;
    uint32_t sentinel = 7;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < N; ++i) {
        values_buf[i] = 250u + (uint32_t)i;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    l1_branch1(values_buf, N, 1u, 512u, 0x5555ffffu);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    for (i = 0; i < N; ++i) {
        uint32_t expected = (i <= 6) ? (500u + 2u * (uint32_t)i) : 0x5555ffffu;
        if (values_buf[i] != expected) {
            if (mismatch < 8) {
                printf("mismatch values[%d]=%08x expect=%08x\n",
                       i, (unsigned)values_buf[i], (unsigned)expected);
            }
            mismatch++;
        }
    }

    for (i = 0; i < 6; ++i) {
        edge_buf[i] = edge_init[i];
    }
    l1_branch1(edge_buf, 6, 1u, 512u, 0x5555ffffu);
    for (i = 0; i < 6; ++i) {
        if (edge_buf[i] != edge_exp[i]) {
            mismatch++;
        }
    }
    l1_branch1(&sentinel, 0, 1u, 0u, 0u);
    l1_branch1(&sentinel, -1, 1u, 0u, 0u);
    if (sentinel != 7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_branch1",
                               "rocket_scalar",
                               "N=32 UINT32 shl+sat branch (+edge/len<=0 checks)",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_branch1.c on Rocket RV64GC");
}
