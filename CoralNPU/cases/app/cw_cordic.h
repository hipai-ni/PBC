#ifndef CW_CORDIC_H
#define CW_CORDIC_H

#include "cw_int.h"

/* Circular CORDIC, 16 iterations. Angle unit: pi = 32768.
 * atan(2^-i) rounded to that unit. Gain K = 19898 (Q15).
 */

static const int32_t cw_atan_q15[16] = {
    8192, 4836, 2555, 1297, 651, 326, 163, 81,
    41, 20, 10, 5, 3, 1, 1, 0
};

static inline int32_t cw_cordic_shift(int32_t v, int s)
{
    return (int32_t)((int64_t)v >> s);
}

static inline void cw_cordic_cossin(int32_t theta, int32_t *c, int32_t *s)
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
        int32_t xsh = cw_cordic_shift(x, i);
        int32_t ysh = cw_cordic_shift(y, i);
        int32_t x_n, y_n;
        if (z >= 0) {
            x_n = cw_sat32((int64_t)x - ysh);
            y_n = cw_sat32((int64_t)y + xsh);
            z = cw_sat32((int64_t)z - cw_atan_q15[i]);
        } else {
            x_n = cw_sat32((int64_t)x + ysh);
            y_n = cw_sat32((int64_t)y - xsh);
            z = cw_sat32((int64_t)z + cw_atan_q15[i]);
        }
        x = x_n;
        y = y_n;
    }
    *c = x;
    *s = y;
}

static inline int32_t cw_cordic_atan2(int32_t y0, int32_t x0)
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
        int32_t xsh = cw_cordic_shift(x, i);
        int32_t ysh = cw_cordic_shift(y, i);
        int32_t x_n, y_n;
        if (y >= 0) {
            x_n = cw_sat32((int64_t)x + ysh);
            y_n = cw_sat32((int64_t)y - xsh);
            z = cw_sat32((int64_t)z + cw_atan_q15[i]);
        } else {
            x_n = cw_sat32((int64_t)x - ysh);
            y_n = cw_sat32((int64_t)y + xsh);
            z = cw_sat32((int64_t)z - cw_atan_q15[i]);
        }
        x = x_n;
        y = y_n;
    }
    return z;
}

#endif
