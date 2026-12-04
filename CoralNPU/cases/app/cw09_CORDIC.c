#include "cw_int.h"

/* Full circular CORDIC. Bodies used to live only in cw_cordic.h
 * (cw_cordic_cossin, cw_cordic_atan2). This file is the case source.
 * Angle unit: pi = 32768. K = 19898. 16 iterations.
 */

static const int32_t cw_atan_q15_local[16] = {
    8192, 4836, 2555, 1297, 651, 326, 163, 81,
    41, 20, 10, 5, 3, 1, 1, 0
};

static int32_t cordic_shift(int32_t v, int s)
{
    return (int32_t)((int64_t)v >> s);
}

static void cordic_cossin(int32_t theta, int32_t *c, int32_t *s)
{
    const int32_t K = 19898;
    int64_t zz = (int64_t)theta % 65536;
    int32_t x, y, z;
    int i;

    if (zz > 32768) zz -= 65536;
    if (zz <= -32768) zz += 65536;
    z = (int32_t)zz;
    x = K;
    y = 0;
    if (z > CW_HPI_Q15) {
        z -= CW_PI_Q15;
        x = -K;
    }
    if (z < -CW_HPI_Q15) {
        z += CW_PI_Q15;
        x = -K;
    }
    for (i = 0; i < 16; i++) {
        int32_t xsh = cordic_shift(x, i);
        int32_t ysh = cordic_shift(y, i);
        int32_t x_n, y_n;
        if (z >= 0) {
            x_n = cw_sat32((int64_t)x - ysh);
            y_n = cw_sat32((int64_t)y + xsh);
            z = cw_sat32((int64_t)z - cw_atan_q15_local[i]);
        } else {
            x_n = cw_sat32((int64_t)x + ysh);
            y_n = cw_sat32((int64_t)y - xsh);
            z = cw_sat32((int64_t)z + cw_atan_q15_local[i]);
        }
        x = x_n;
        y = y_n;
    }
    *c = x;
    *s = y;
}

static int32_t cordic_atan2(int32_t y0, int32_t x0)
{
    int32_t x = x0;
    int32_t y = y0;
    int32_t z = 0;
    int i;

    if (x < 0) {
        x = (x == (int32_t)(-2147483647 - 1)) ? 2147483647 : -x;
        y = (y == (int32_t)(-2147483647 - 1)) ? 2147483647 : -y;
        z = (y0 >= 0) ? CW_PI_Q15 : -CW_PI_Q15;
    }
    for (i = 0; i < 16; i++) {
        int32_t xsh = cordic_shift(x, i);
        int32_t ysh = cordic_shift(y, i);
        int32_t x_n, y_n;
        if (y >= 0) {
            x_n = cw_sat32((int64_t)x + ysh);
            y_n = cw_sat32((int64_t)y - xsh);
            z = cw_sat32((int64_t)z + cw_atan_q15_local[i]);
        } else {
            x_n = cw_sat32((int64_t)x - ysh);
            y_n = cw_sat32((int64_t)y + xsh);
            z = cw_sat32((int64_t)z - cw_atan_q15_local[i]);
        }
        x = x_n;
        y = y_n;
    }
    return z;
}

void CORDIC(int32_t angle, int32_t *sin_out, int32_t *cos_out, int32_t *atan_out)
{
    cordic_cossin(angle, cos_out, sin_out);
    *atan_out = cordic_atan2(*sin_out, *cos_out);
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t s, c, a;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    CORDIC(0, &s, &c, &a);
    if (!(c > 32000 && c < 33500 && s > -80 && s < 80 && a > -80 && a < 80))
        fail = 1;
    CORDIC(8192, &s, &c, &a);
    t1 = perf_monitor_end();
    if (!(s > 22000 && s < 24500 && c > 22000 && c < 24500 && a > 7800 && a < 8600))
        fail = 1;
    printf("LAT CORDIC cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "CORDIC: FAIL\n" : "CORDIC: PASS\n");
    return fail;
}
