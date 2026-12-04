#include "cw_int.h"

/* Piecewise linear interpolation.
 * Outside [xp[0], xp[n-1]]: clamp to endpoint yp.
 * Inside: find segment i with xp[i] <= x <= xp[i+1], then
 *   t = ((x-xp[i])<<15) / (xp[i+1]-xp[i])   (Q15; den==0 -> yp[i])
 *   y = (yp[i]*(Q15-t) + yp[i+1]*t) >> 15
 * Precision: int32 I/O; widen to int64 only for mul/div then cw_sat32 (max-32 contract).
 * Review 2026-11-22: n=16 knots; selftest runs 16 queries.
 */
int32_t linear_interpolation(const int32_t *xp, const int32_t *yp, int32_t n, int32_t x)
{
    int32_t i;
    if (n <= 0) return 0;
    if (x <= xp[0]) return yp[0];
    if (x >= xp[n - 1]) return yp[n - 1];
    for (i = 0; i < n - 1; i++) {
        if (x >= xp[i] && x <= xp[i + 1]) {
            int32_t den = xp[i + 1] - xp[i];
            int32_t t;
            if (den == 0) return yp[i];
            t = cw_sat32((((int64_t)x - xp[i]) << 15) / den);
            return cw_sat32((((int64_t)yp[i] * (CW_Q15 - t)) + ((int64_t)yp[i + 1] * t)) >> 15);
        }
    }
    return yp[n - 1];
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

enum { N_KNOT = 16, N_QUERY = 16 };

int main(void)
{
    int32_t xp[N_KNOT], yp[N_KNOT], xq[N_QUERY], y[N_QUERY];
    int32_t expect[N_QUERY] = {
        0, 50, 150, 250, 350, 450, 550, 650,
        750, 850, 950, 1050, 1150, 1250, 1350, 1500
    };
    int32_t i, fail = 0;
    uint64_t t0, t1;

    for (i = 0; i < N_KNOT; i++) {
        xp[i] = i * 10;
        yp[i] = i * 100;
    }
    /* 16 queries: clamp-low, 14 midpoints, clamp-high */
    xq[0] = -5;
    for (i = 1; i < N_QUERY - 1; i++)
        xq[i] = 5 + 10 * (i - 1);
    xq[N_QUERY - 1] = 200;

    t0 = perf_monitor_start();
    for (i = 0; i < N_QUERY; i++)
        y[i] = linear_interpolation(xp, yp, N_KNOT, xq[i]);
    t1 = perf_monitor_end();

    for (i = 0; i < N_QUERY; i++) {
        if (y[i] != expect[i])
            fail = 1;
    }
    printf("EXPECT=");
    for (i = 0; i < N_QUERY; i++)
        printf("%s%d", i ? "," : "", y[i]);
    printf("\n");
    printf("LAT linear_interpolation cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "linear_interpolation: FAIL\n" : "linear_interpolation: PASS\n");
    return fail;
}
