/*
 * l1_indirect_gemmini.c
 * 同源链接 ref_c/l1/l1_indirect.c (-DL1_REFERENCE_ONLY)，
 * 在 Rocket RV64GC 标量核上直跑并校验带范围检查的间接访存直方图更新与写流语义。
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "gemmini_bench.h"

extern int l1_indirect(const int32_t *input, uint32_t *output, int in_len,
                       uint32_t *write_values);

enum { N = 32, EXP_UPDATES = 28 };
static const int32_t input_buf[N] = {
    0, 0, 1, -1, 31, 31, 32, 2, 2, 2, 1, 0, 4, 4, 4, 4,
    31, 3, 3, 3, 0, 1, -2, 33, 2, 31, 31, 0, 4, 3, 2, 1
};
static const uint32_t expected_stream[EXP_UPDATES] = {
    11, 12, 12, 0xffffffffu, 0, 13, 14, 15,
    13, 13, 15, 16, 17, 18, 1, 14, 15, 16, 14, 14, 16, 2, 3, 15, 19, 17, 17, 15
};
static const uint32_t first_bins[5] = {15, 15, 17, 17, 19};
static uint32_t bins_buf[N];
static uint32_t stream_buf[N];

int main(void)
{
    int i;
    int mismatch = 0;
    uint32_t sentinel = 7;
    uint64_t t0, t1, i0, i1;

    for (i = 0; i < N; ++i) {
        bins_buf[i] = (i == 31) ? 0xfffffffeu : (10u + (uint32_t)i);
        stream_buf[i] = 0xdeadbeefu;
    }

    t0 = gemmini_rdcycle();
    i0 = gemmini_rdinstret();
    int count = l1_indirect(input_buf, bins_buf, N, stream_buf);
    i1 = gemmini_rdinstret();
    t1 = gemmini_rdcycle();

    if (count != EXP_UPDATES) {
        printf("FAIL: l1_indirect count=%d expect=%d\n", count, EXP_UPDATES);
        mismatch++;
    }
    for (i = 0; i < EXP_UPDATES; ++i) {
        if (stream_buf[i] != expected_stream[i]) {
            if (mismatch < 8) {
                printf("mismatch stream[%d]=%08x expect=%08x\n",
                       i, (unsigned)stream_buf[i], (unsigned)expected_stream[i]);
            }
            mismatch++;
        }
    }
    for (i = EXP_UPDATES; i < N; ++i) {
        if (stream_buf[i] != 0xdeadbeefu) {
            mismatch++;
        }
    }
    for (i = 0; i < N; ++i) {
        uint32_t expected = (i < 5) ? first_bins[i] : ((i == 31) ? 3u : (10u + (uint32_t)i));
        if (bins_buf[i] != expected) {
            if (mismatch < 8) {
                printf("mismatch bin[%d]=%08x expect=%08x\n",
                       i, (unsigned)bins_buf[i], (unsigned)expected);
            }
            mismatch++;
        }
        bins_buf[i] = (i == 31) ? 0xfffffffeu : (10u + (uint32_t)i);
    }

    /* write_values == NULL 与空长度边界校验 */
    if (l1_indirect(input_buf, bins_buf, N, NULL) != EXP_UPDATES) {
        mismatch++;
    }
    for (i = 0; i < N; ++i) {
        uint32_t expected = (i < 5) ? first_bins[i] : ((i == 31) ? 3u : (10u + (uint32_t)i));
        if (bins_buf[i] != expected) {
            mismatch++;
        }
    }
    if (l1_indirect(input_buf, &sentinel, 0, NULL) != 0 || sentinel != 7) {
        mismatch++;
    }
    if (l1_indirect(input_buf, &sentinel, -1, NULL) != 0 || sentinel != 7) {
        mismatch++;
    }

    uint64_t cyc = t1 - t0;
    uint64_t ins = i1 - i0;
    return gemmini_emit_report("l1_indirect",
                               "rocket_scalar",
                               "N=32 signed indices (28 valid updates) histogram",
                               "item",
                               (uint64_t)N,
                               cyc,
                               ins,
                               cyc,
                               ins,
                               mismatch,
                               0,
                               0u,
                               "same-source ref_c/l1/l1_indirect.c on Rocket RV64GC");
}
