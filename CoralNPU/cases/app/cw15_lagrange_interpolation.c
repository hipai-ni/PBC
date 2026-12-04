#include "cw_int.h"

/* Lagrange interpolation. Each basis factor is Q15.
 * A zero denominator returns 0 for the whole call.
 */
int32_t lagrange_interpolation(const int32_t *xp, const int32_t *yp, int32_t n, int32_t x)
{
    int32_t i, j;
    int32_t y = 0;
    for (i = 0; i < n; i++) {
        int32_t li = CW_Q15;
        for (j = 0; j < n; j++) {
            int32_t den;
            int32_t factor;
            if (i == j) continue;
            den = xp[i] - xp[j];
            if (den == 0) return 0;
            factor = cw_sat32((((int64_t)x - xp[j]) << 15) / den);
            li = cw_q15_mul(li, factor);
        }
        y = cw_sat32((int64_t)y + (((int64_t)yp[i] * li) >> 15));
    }
    return y;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t xp[2] = {0, 10}, yp[2] = {0, 100};
    int32_t y;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    y = lagrange_interpolation(xp, yp, 2, 5);
    t1 = perf_monitor_end();
    if (y != 50)
        fail = 1;
    printf("LAT lagrange_interpolation cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "lagrange_interpolation: FAIL\n" : "lagrange_interpolation: PASS\n");
    return fail;
}
