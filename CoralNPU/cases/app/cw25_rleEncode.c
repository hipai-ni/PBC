#include "cw_int.h"

/* Run-length encode. out is [value, count, ...]. count stops at 255.
 * Returns the number of pairs.
 */
int32_t rleEncode(const int32_t *in, int32_t n, int32_t *out)
{
    int32_t i = 0, p = 0;
    while (i < n) {
        int32_t v = in[i];
        int32_t c = 1;
        while (i + c < n && in[i + c] == v && c < 255) c++;
        out[p++] = v;
        out[p++] = c;
        i += c;
    }
    return p / 2;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t in[5] = {1, 1, 1, 2, 2};
    int32_t enc[8];
    int32_t pairs;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    pairs = rleEncode(in, 5, enc);
    t1 = perf_monitor_end();
    if (!(pairs == 2 && enc[0] == 1 && enc[1] == 3 && enc[2] == 2 && enc[3] == 2))
        fail = 1;
    printf("LAT rleEncode cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "rleEncode: FAIL\n" : "rleEncode: PASS\n");
    return fail;
}
