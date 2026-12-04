#include "cw_int.h"

/* Scalar Kalman. z, q, r, x_est are int32 in the measurement unit.
 * p starts at 1. The gain is Q15:
 *   K = (p_pred << 15) / (p_pred + r)    (toward-zero division)
 *   x = x_pred + (K * (z - x_pred) >> 15)
 *   p = ((32768 - K) * p_pred) >> 15
 * p_pred + r == 0 uses K = 32768.
 */
void kalman_filter(const int32_t *z, int32_t n, int32_t q, int32_t r,
                   int32_t *x_est, int32_t *p_est)
{
    int32_t i;
    int32_t x = (n > 0) ? z[0] : 0;
    int32_t p = 1;

    for (i = 0; i < n; i++) {
        int32_t x_pred = x;
        int32_t p_pred = cw_sat32((int64_t)p + q);
        int32_t den = cw_sat32((int64_t)p_pred + r);
        int32_t K = (den == 0) ? CW_Q15 : cw_sat32(((int64_t)p_pred << 15) / den);
        int32_t innov = cw_sat32((int64_t)z[i] - x_pred);
        x = cw_sat32((int64_t)x_pred + (((int64_t)K * innov) >> 15));
        p = cw_sat32(((int64_t)(CW_Q15 - K) * p_pred) >> 15);
        x_est[i] = x;
        p_est[i] = p;
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t z[2] = {4, 9};
    int32_t xe[2], pe[2];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    kalman_filter(z, 2, 0, 1, xe, pe);
    t1 = perf_monitor_end();
    if (!(xe[0] == 4 && xe[1] == 4 && pe[0] == 0 && pe[1] == 0))
        fail = 1;
    printf("LAT kalman_filter cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "kalman_filter: FAIL\n" : "kalman_filter: PASS\n");
    return fail;
}
