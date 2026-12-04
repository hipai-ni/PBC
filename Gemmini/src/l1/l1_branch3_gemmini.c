/*
 * l1_branch3_gemmini.c
 * 同源链接 ref_c/l1/l1_branch3.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验变长 while（skip x==5, break x==4, else x+10）。
 * 工作量分母对齐 arch_ppa：默认输入容量 32，早退检查 17 项，有效压紧输出 15 项。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern int l1_branch3(const int32_t *input, int32_t *output, int len);

enum { IN_LEN = 32, EXP_OUT = 15 };
static int32_t input_buf[IN_LEN];
static int32_t out_buf[IN_LEN];
static const int32_t expected_buf[EXP_OUT] = {
    20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35
};
static const int32_t skip_stop_buf[4] = {5, 5, 4, 1};
static const int32_t mixed_buf[5] = {5, -10, 3, 5, 0};

int main(void)
{
    int i;
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < IN_LEN; ++i) {
        input_buf[i] = (i == 3) ? 5 : ((i == 16) ? 4 : (i + 10));
        out_buf[i] = -7;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    int count = l1_branch3(input_buf, out_buf, IN_LEN);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    if (count != EXP_OUT) {
        printf("FAIL: l1_branch3 count=%d expect=%d\n", count, EXP_OUT);
        mismatch++;
    }
    for (i = 0; i < EXP_OUT; ++i) {
        if (out_buf[i] != expected_buf[i]) {
            if (mismatch < 8) {
                printf("mismatch out[%d]=%d expect=%d\n",
                       i, (int)out_buf[i], (int)expected_buf[i]);
            }
            mismatch++;
        }
    }
    for (i = EXP_OUT; i < IN_LEN; ++i) {
        if (out_buf[i] != -7) {
            mismatch++;
        }
    }

    /* 边界样例校验 */
    out_buf[0] = -7;
    if (l1_branch3(skip_stop_buf, out_buf, 4) != 0 || out_buf[0] != -7) {
        mismatch++;
    }
    if (l1_branch3(mixed_buf, out_buf, 5) != 3 ||
        out_buf[0] != 0 || out_buf[1] != 13 || out_buf[2] != 10) {
        mismatch++;
    }
    out_buf[0] = -7;
    if (l1_branch3(input_buf, out_buf, 0) != 0 || out_buf[0] != -7) {
        mismatch++;
    }
    if (l1_branch3(input_buf, out_buf, -1) != 0 || out_buf[0] != -7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_branch3",
                               "rocket_scalar",
                               "in_cap=32 checked=17 out_len=15 var-while",
                               "item",
                               (uint64_t)EXP_OUT,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_branch3.c on Rocket RV64GC (work=15 outputs)");
}
