#include "cw_int.h"

/* Fit y = a*x + b. Sums are 32-bit wrap. Division truncates toward 0.
 * den == 0 or n == 0 writes a = 0, b = 0.
 */
void least_square_linear(const int32_t *x, const int32_t *y, int32_t n,
                         int32_t *a, int32_t *b)
{
    int32_t i;
    int32_t sx = 0, sy = 0, sxx = 0, sxy = 0;
    int32_t den, av, bv;

    for (i = 0; i < n; i++) {
        sx = cw_add32(sx, x[i]);
        sy = cw_add32(sy, y[i]);
        sxx = cw_add32(sxx, cw_mullo(x[i], x[i]));
        sxy = cw_add32(sxy, cw_mullo(x[i], y[i]));
    }
    den = cw_add32(cw_mullo(n, sxx), (int32_t)(0u - (uint32_t)cw_mullo(sx, sx)));
    if (n == 0 || den == 0) {
        *a = 0;
        *b = 0;
        return;
    }
    av = cw_add32(cw_mullo(n, sxy), (int32_t)(0u - (uint32_t)cw_mullo(sx, sy))) / den;
    bv = cw_add32(sy, (int32_t)(0u - (uint32_t)cw_mullo(av, sx))) / n;
    *a = av;
    *b = bv;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[3] = {1, 2, 3}, y[3] = {2, 4, 6}, a, b;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    least_square_linear(x, y, 3, &a, &b);
    t1 = perf_monitor_end();
    if (!(a == 2 && b == 0))
        fail = 1;
    printf("LAT least_square_linear cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "least_square_linear: FAIL\n" : "least_square_linear: PASS\n");
    return fail;
}
