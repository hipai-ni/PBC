#include "cw_int.h"

/* y = A*x, A in CSR. Each product is low-32, then accumulated in int32. */
void SpMV(int32_t nrows, const int32_t *rowptr, const int32_t *colind,
          const int32_t *vals, const int32_t *x, int32_t *y)
{
    int32_t i, k;
    for (i = 0; i < nrows; i++) {
        int32_t sum = 0;
        for (k = rowptr[i]; k < rowptr[i + 1]; k++)
            sum = cw_sat32((int64_t)sum + cw_mullo(vals[k], x[colind[k]]));
        y[i] = sum;
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t rowptr[3] = {0, 2, 3};
    int32_t colind[3] = {0, 1, 2};
    int32_t vals[3] = {2, 3, 4};
    int32_t x[3] = {5, 6, 7};
    int32_t y[2];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    SpMV(2, rowptr, colind, vals, x, y);
    t1 = perf_monitor_end();
    if (!(y[0] == 28 && y[1] == 28))
        fail = 1;
    printf("LAT SpMV cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "SpMV: FAIL\n" : "SpMV: PASS\n");
    return fail;
}
