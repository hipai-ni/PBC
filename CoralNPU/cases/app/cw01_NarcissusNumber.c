#include "cw_int.h"

/* Triple loop. Already integer in l1_case_world.c. Cube sum uses low 32 bits. */
int32_t NarcissusNumber(int32_t *out, int32_t out_cap)
{
    int32_t count = 0;
    int32_t i, j, k;

    for (i = 1; i <= 9; i++) {
        for (j = 0; j <= 9; j++) {
            for (k = 0; k <= 9; k++) {
                int32_t n = i * 100 + j * 10 + k;
                int32_t s = cw_mullo(cw_mullo(i, i), i)
                          + cw_mullo(cw_mullo(j, j), j)
                          + cw_mullo(cw_mullo(k, k), k);
                if (s == n) {
                    if (count < out_cap)
                        out[count] = n;
                    count++;
                }
            }
        }
    }
    return count;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t nar[8];
    int32_t ncount;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    ncount = NarcissusNumber(nar, 8);
    t1 = perf_monitor_end();
	
    if (!(ncount == 4 && nar[0] == 153 && nar[1] == 370 && nar[2] == 371 && nar[3] == 407))
        fail = 1;
    printf("LAT NarcissusNumber cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "NarcissusNumber: FAIL\n" : "NarcissusNumber: PASS\n");
    return fail;
}
