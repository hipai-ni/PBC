#include "cw_int.h"

/* 5-point stencil. Missing neighbors copy the center.
 * Float 0.2 * sum becomes truncating integer (sum / 5).
 */
void Stencil(const int32_t *in, int32_t *out, int32_t h, int32_t w)
{
    int32_t i, j;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            int32_t c = in[i * w + j];
            int32_t n = (i > 0) ? in[(i - 1) * w + j] : c;
            int32_t s = (i < h - 1) ? in[(i + 1) * w + j] : c;
            int32_t e = (j < w - 1) ? in[i * w + (j + 1)] : c;
            int32_t ww = (j > 0) ? in[i * w + (j - 1)] : c;
            int32_t sum = cw_sat32((int64_t)c + n + s + e + ww);
            out[i * w + j] = sum / 5;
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
    int32_t in[1] = {7}, out[1];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    Stencil(in, out, 1, 1);
    t1 = perf_monitor_end();
    if (out[0] != 7)
        fail = 1;
    printf("LAT Stencil cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "Stencil: FAIL\n" : "Stencil: PASS\n");
    return fail;
}
