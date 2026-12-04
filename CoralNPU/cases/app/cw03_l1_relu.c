// Description:
//     Signed integer reference for l1_relu.v: y[i] = max(x[i], 0).
//     This is the current integer case, not the original float host API.
//     For n > 0, x and y each contain n elements; exact in-place use is valid.
//     Other overlapping buffers are outside the contract. n <= 0 writes nothing.
// Revision:
//     r0p0: Add the case-local C reference. 2026/09/15
// ToDo:
//     None. C results alone do not establish UPU execution or timing.

#include <stdint.h>

// ============ 1. Elementwise integer ReLU ============
void relu(const int32_t *x, int32_t *y, int n)
{
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] > 0 ? x[i] : 0;
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[4] = {-2, 0, 3, -1};
    int32_t y[4];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    relu(x, y, 4);
    t1 = perf_monitor_end();
    if (!(y[0] == 0 && y[1] == 0 && y[2] == 3 && y[3] == 0))
        fail = 1;
    printf("LAT l1_relu cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "l1_relu: FAIL\n" : "l1_relu: PASS\n");
    return fail;
}
