/*
 * l1_simple_gemmini.c
 * 同源链接 ref_c/l1/l1_simple.c (-DL1_REFERENCE_ONLY)，
 * 在 GemminiRocketConfig 仿真器 Rocket 核上直跑并校验 INT32 回绕与边界语义。
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern int l1_simple(const int32_t *A, int32_t *Y, int in_len, int32_t s);

enum { N = 16 };
static int32_t input_buf[N];
static int32_t out_buf[N];

int main(void)
{
    int i;
    int mismatch = 0;
    uint64_t t0, t1, i0, i1;
    int32_t wrap_in = INT32_MAX;
    int32_t wrap_out = 0;
    int32_t sentinel = 7;

    for (i = 0; i < N; ++i) {
        input_buf[i] = (int32_t)(0x01230000u + (uint32_t)i);
        out_buf[i] = 0;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    int n_out = l1_simple(input_buf, out_buf, N, 0x12340000);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    if (n_out != N) {
        printf("FAIL: l1_simple returned %d expected %d\n", n_out, N);
        mismatch++;
    }
    for (i = 0; i < N; ++i) {
        uint32_t exp = 0x13570000u + (uint32_t)i;
        if ((uint32_t)out_buf[i] != exp) {
            if (mismatch < 8) {
                printf("mismatch out[%d]=%08x expect=%08x\n",
                       i, (unsigned)out_buf[i], (unsigned)exp);
            }
            mismatch++;
        }
    }

    /* 边界与 32 位回绕语义校验（不计入主区间周期） */
    if (l1_simple(&wrap_in, &wrap_out, 1, 1) != 1 || (uint32_t)wrap_out != 0x80000000u) {
        printf("FAIL: wraparound check\n");
        mismatch++;
    }
    if (l1_simple(input_buf, &sentinel, 0, 1) != 0 || sentinel != 7) {
        printf("FAIL: len=0 guard check\n");
        mismatch++;
    }
    if (l1_simple(input_buf, &sentinel, -1, 1) != 0 || sentinel != 7) {
        printf("FAIL: len<0 guard check\n");
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_simple",
                               "rocket_scalar",
                               "N=16 INT32 add scalar (+wrap/len<=0 checks)",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_simple.c on Rocket RV64GC");
}
