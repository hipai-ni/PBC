#include "cw_int.h"

void MaxPool2D(const int32_t *x, int32_t h, int32_t w, int32_t ksize, int32_t stride,
               int32_t *y, int32_t *oh, int32_t *ow)
{
    int32_t i, j, ki, kj, r, c;
    int32_t out_h, out_w;

    if (ksize <= 0 || stride <= 0 || h < ksize || w < ksize) {
        *oh = 0;
        *ow = 0;
        return;
    }
    out_h = (h - ksize) / stride + 1;
    out_w = (w - ksize) / stride + 1;
    *oh = out_h;
    *ow = out_w;
    for (r = 0, i = 0; i + ksize <= h; i += stride, r++) {
        for (c = 0, j = 0; j + ksize <= w; j += stride, c++) {
            int32_t mx = x[i * w + j];
            for (ki = 0; ki < ksize; ki++) {
                for (kj = 0; kj < ksize; kj++) {
                    int32_t v = x[(i + ki) * w + (j + kj)];
                    if (v > mx) mx = v;
                }
            }
            y[r * out_w + c] = mx;
        }
    }
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[4] = {1, 5, 3, 9}, y[4], oh = 0, ow = 0;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    MaxPool2D(x, 2, 2, 2, 2, y, &oh, &ow);
    t1 = perf_monitor_end();
    if (!(oh == 1 && ow == 1 && y[0] == 9))
        fail = 1;
    printf("LAT MaxPool2D cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "MaxPool2D: FAIL\n" : "MaxPool2D: PASS\n");
    return fail;
}
