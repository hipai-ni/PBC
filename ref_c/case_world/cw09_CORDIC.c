/* ============================================================================
 * File: cw09_CORDIC.c
 * Description:
 *     Fixed-point Q1.15 circular CORDIC (cossin + atan2) in int32.
 *     Angle unit: pi = 32768, 2*pi = 65536, gain K = 19898, 16 iterations.
 * Revision:
 *     r0p0: Fixed-point CORDIC reference. 2026/10/19
 *     r0p1: Standalone clean C without private headers; multi-quadrant selftest. 2026/11/26
 * ============================================================================ */

#include <limits.h>
#include <stdint.h>

#define CORDIC_PI_Q15   32768
#define CORDIC_HPI_Q15  16384
#define CORDIC_K_Q15    19898

static const int32_t cordic_atan_q15[16] = {
    8192, 4836, 2555, 1297, 651, 326, 163, 81,
    41, 20, 10, 5, 3, 1, 1, 0
};

static int32_t cordic_sat32(int64_t v)
{
    if (v > (int64_t)INT32_MAX) return INT32_MAX;
    if (v < (int64_t)INT32_MIN) return INT32_MIN;
    return (int32_t)v;
}

static int32_t cordic_ashr(int32_t v, int s)
{
    return (int32_t)((int64_t)v >> s);
}

static void cordic_cossin(int32_t theta, int32_t *c, int32_t *s)
{
    int64_t zz = (int64_t)theta % 65536;
    int32_t x, y, z;
    int i;

    if (zz > CORDIC_PI_Q15) zz -= 65536;
    if (zz <= -CORDIC_PI_Q15) zz += 65536;
    z = (int32_t)zz;
    x = CORDIC_K_Q15;
    y = 0;

    if (z > CORDIC_HPI_Q15) {
        z -= CORDIC_PI_Q15;
        x = -CORDIC_K_Q15;
    } else if (z < -CORDIC_HPI_Q15) {
        z += CORDIC_PI_Q15;
        x = -CORDIC_K_Q15;
    }

    for (i = 0; i < 16; ++i) {
        int32_t xsh = cordic_ashr(x, i);
        int32_t ysh = cordic_ashr(y, i);
        int32_t x_n, y_n;
        if (z >= 0) {
            x_n = cordic_sat32((int64_t)x - ysh);
            y_n = cordic_sat32((int64_t)y + xsh);
            z = cordic_sat32((int64_t)z - cordic_atan_q15[i]);
        } else {
            x_n = cordic_sat32((int64_t)x + ysh);
            y_n = cordic_sat32((int64_t)y - xsh);
            z = cordic_sat32((int64_t)z + cordic_atan_q15[i]);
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
        x = (x == INT32_MIN) ? INT32_MAX : -x;
        y = (y == INT32_MIN) ? INT32_MAX : -y;
        z = (y0 >= 0) ? CORDIC_PI_Q15 : -CORDIC_PI_Q15;
    }
    for (i = 0; i < 16; ++i) {
        int32_t xsh = cordic_ashr(x, i);
        int32_t ysh = cordic_ashr(y, i);
        int32_t x_n, y_n;
        if (y >= 0) {
            x_n = cordic_sat32((int64_t)x + ysh);
            y_n = cordic_sat32((int64_t)y - xsh);
            z = cordic_sat32((int64_t)z + cordic_atan_q15[i]);
        } else {
            x_n = cordic_sat32((int64_t)x - ysh);
            y_n = cordic_sat32((int64_t)y + xsh);
            z = cordic_sat32((int64_t)z - cordic_atan_q15[i]);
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

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    int32_t s, c, a;
    int fail = 0;

    CORDIC(0, &s, &c, &a);
    if (!(c > 32700 && c < 32850 && s > -50 && s < 50 && a > -50 && a < 50)) fail = 1;

    CORDIC(8192, &s, &c, &a); /* +45 deg */
    if (!(s > 23100 && s < 23250 && c > 23100 && c < 23250 && a > 8150 && a < 8240)) fail = 1;

    CORDIC(-24576, &s, &c, &a); /* -135 deg (3rd quadrant) */
    if (!(s < -23100 && s > -23250 && c < -23100 && c > -23250 && a < -24500 && a > -24650)) fail = 1;

    printf("CORDIC(int32 Q1.15, 3 angles): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
