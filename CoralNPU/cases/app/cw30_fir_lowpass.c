#include "cw_int.h"

/* FIR. y[i] = sum_k low32(b[k] * x[i-k]) for i-k >= 0. Sum saturates to int32. */
void fir_lowpass(const int32_t *x, int32_t n, const int32_t *b, int32_t taps, int32_t *y)
{
    int32_t i, k;
    for (i = 0; i < n; i++) {
        int32_t s = 0;
        for (k = 0; k < taps; k++) {
            int32_t idx = i - k;
            if (idx >= 0)
                s = cw_sat32((int64_t)s + cw_mullo(b[k], x[idx]));
        }
        y[i] = s;
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[3] = {2, 3, 4};
    int32_t b[2] = {1, 1};
    int32_t y[3];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    fir_lowpass(x, 3, b, 2, y);
    t1 = perf_monitor_end();
    if (!(y[0] == 2 && y[1] == 5 && y[2] == 7))
        fail = 1;
    printf("LAT fir_lowpass cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "fir_lowpass: FAIL\n" : "fir_lowpass: PASS\n");
    return fail;
}
