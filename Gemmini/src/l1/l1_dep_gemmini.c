/*
 * l1_dep_gemmini.c
 * 同源链接 ref_c/l1/l1_dep.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验串行数据依赖递推与 32 位回绕语义。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern void l1_dep(uint32_t *output, int len, uint32_t init0, uint32_t init1);

enum { N = 32 };
static const uint32_t expected_buf[N] = {
    2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584,
    4181, 6765, 10946, 17711, 28657, 46368, 75025, 121393,
    196418, 317811, 514229, 832040, 1346269, 2178309, 3524578, 5702887
};
static const uint32_t expected_wrap[4] = {0u, 1u, 1u, 2u};
static uint32_t out_buf[N];
static uint32_t wrap_buf[4];

int main(void)
{
    int i;
    int mismatch = 0;
    uint32_t sentinel = 7;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < N; ++i) {
        out_buf[i] = 0;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    l1_dep(out_buf, N, 1u, 1u);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    for (i = 0; i < N; ++i) {
        if (out_buf[i] != expected_buf[i]) {
            if (mismatch < 8) {
                printf("mismatch out[%d]=%08x expect=%08x\n",
                       i, (unsigned)out_buf[i], (unsigned)expected_buf[i]);
            }
            mismatch++;
        }
    }

    /* 32 位回绕与空长度校验 */
    l1_dep(wrap_buf, 4, 0xffffffffu, 1u);
    for (i = 0; i < 4; ++i) {
        if (wrap_buf[i] != expected_wrap[i]) {
            mismatch++;
        }
    }
    l1_dep(&sentinel, 0, 1u, 1u);
    l1_dep(&sentinel, -1, 1u, 1u);
    if (sentinel != 7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_dep",
                               "rocket_scalar",
                               "N=32 UINT32 Fibonacci serial recurrence",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_dep.c on Rocket RV64GC");
}
