/*
 * l1_compute_gemmini.c
 * 同源链接 ref_c/l1/l1_compute.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验 32 位高低半字交换及边界语义。
 */
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern uint32_t l1_compute_swap16(uint32_t x);
extern int l1_compute(const uint32_t *A, uint32_t *Y, int in_len, int addr_start);

enum { IN_CAP = 32, N = 16, ADDR_START = 16 };
static uint32_t input_buf[IN_CAP];
static uint32_t out_buf[N];

int main(void)
{
    int i;
    int mismatch = 0;
    uint32_t sentinel = 7;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < IN_CAP; ++i) {
        input_buf[i] = 0x12345678u + (uint32_t)i;
    }
    for (i = 0; i < N; ++i) {
        out_buf[i] = 0;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    int count = l1_compute(input_buf, out_buf, N, ADDR_START);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    if (count != N) {
        printf("FAIL: l1_compute count=%d expect=%d\n", count, N);
        mismatch++;
    }
    for (i = 0; i < N; ++i) {
        uint32_t expected = 0x56881234u + ((uint32_t)i << 16);
        if (out_buf[i] != expected) {
            if (mismatch < 8) {
                printf("mismatch out[%d]=%08x expect=%08x\n",
                       i, (unsigned)out_buf[i], (unsigned)expected);
            }
            mismatch++;
        }
    }

    /* 单元与边界校验（不计入主区间周期） */
    if (l1_compute_swap16(0xa5a55a5au) != 0x5a5aa5a5u) {
        mismatch++;
    }
    if (l1_compute(input_buf, &sentinel, 0, ADDR_START) != 0 || sentinel != 7) {
        mismatch++;
    }
    if (l1_compute(input_buf, &sentinel, -1, ADDR_START) != 0 || sentinel != 7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_compute",
                               "rocket_scalar",
                               "N=16 UINT32 swap16 (addr_start=16)",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_compute.c on Rocket RV64GC");
}
