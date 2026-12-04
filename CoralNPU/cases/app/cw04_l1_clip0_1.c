// Description:
//     Signed integer reference for l1_clip0_1.v: clip to [0, 10].
//     The historical case name is retained; the upper bound is 10, not 1.
//     For n > 0, x and y each contain n elements; exact in-place use is valid.
//     Other overlapping buffers are outside the contract. n <= 0 writes nothing.
// Revision:
//     r0p0: Add the case-local C reference. 2026/09/15
// ToDo:
//     None. C results alone do not establish UPU execution or timing.

#include <stdint.h>

// ============ 1. Elementwise integer clip ============
void clip0_1(const int32_t *x, int32_t *y, int n)
{
    for (int i = 0; i < n; ++i) {
        int32_t value = x[i];
        if (value < 0) value = 0;
        if (value > 10) value = 10;
        y[i] = value;
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[4] = {-1, 5, 10, 11};
    int32_t y[4];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    clip0_1(x, y, 4);
    t1 = perf_monitor_end();
    if (!(y[0] == 0 && y[1] == 5 && y[2] == 10 && y[3] == 10))
        fail = 1;
    printf("LAT l1_clip0_1 cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "l1_clip0_1: FAIL\n" : "l1_clip0_1: PASS\n");
    return fail;
}
