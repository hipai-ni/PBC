/*
 * l1_branch2_gemmini.c
 * 同源链接 ref_c/l1/l1_branch2.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验零游程编码与尾零刷新语义。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern int l1_branch2(const uint32_t *input, uint32_t *output, int in_len);

enum { N = 16, OUT_CAP = 33, EXP_OUT = 24 };
static const uint32_t input_buf[N] = {
    0, 0, 7, 0, 9, 9, 0, 0, 0, 1, 2, 0, 3, 4, 0, 0
};
static const uint32_t expected_buf[EXP_OUT] = {
    2, 0, 1, 7, 1, 0, 1, 9, 1, 9, 3, 0,
    1, 1, 1, 2, 1, 0, 1, 3, 1, 4, 2, 0
};
static const uint32_t zeros_buf[N] = {0};
static uint32_t out_buf[OUT_CAP];

int main(void)
{
    int i;
    int mismatch = 0;
    uint32_t sentinel = 7;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < OUT_CAP; ++i) {
        out_buf[i] = 0xdeadbeefu;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    int count = l1_branch2(input_buf, out_buf, N);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    if (count != EXP_OUT) {
        printf("FAIL: l1_branch2 count=%d expect=%d\n", count, EXP_OUT);
        mismatch++;
    }
    for (i = 0; i < EXP_OUT; ++i) {
        if (out_buf[i] != expected_buf[i]) {
            if (mismatch < 8) {
                printf("mismatch out[%d]=%08x expect=%08x\n",
                       i, (unsigned)out_buf[i], (unsigned)expected_buf[i]);
            }
            mismatch++;
        }
    }
    for (i = EXP_OUT; i < OUT_CAP; ++i) {
        if (out_buf[i] != 0xdeadbeefu) {
            mismatch++;
        }
    }

    /* 全零与边界校验 */
    if (l1_branch2(zeros_buf, out_buf, N) != 2 || out_buf[0] != 16u || out_buf[1] != 0u) {
        mismatch++;
    }
    if (l1_branch2(input_buf, &sentinel, 0) != 0 || sentinel != 7) {
        mismatch++;
    }
    if (l1_branch2(input_buf, &sentinel, -1) != 0 || sentinel != 7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_branch2",
                               "rocket_scalar",
                               "N=16 UINT32 zero-run RLE (out_len=24)",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_branch2.c on Rocket RV64GC");
}
