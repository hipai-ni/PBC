// Description:
//     Integer reference for l1_times_table.v, matching the triangular order
//     in l1_times_table_check.py: i=1..n, j=1..i, append i*j.
//     n <= 0 writes nothing. For n > 0 the caller provides n*(n+1)/2 elements
//     and ensures n <= 46340 so products and the output index fit int32_t.
//     This arithmetic bound does not establish the UPU storage/timing limit.
// Revision:
//     r0p0: Add the case-local C reference. 2026/09/15
// ToDo:
//     None. C results alone do not establish UPU execution or timing.

#include <stdint.h>

// ============ 1. Triangular multiplication table ============
void times_table(int32_t n, int32_t *table)
{
    int32_t index = 0;
    for (int32_t i = 1; i <= n; ++i) {
        for (int32_t j = 1; j <= i; ++j) {
            table[index++] = i * j;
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
    int32_t table[32];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    times_table(6, table);
    t1 = perf_monitor_end();
	
    /* n=4 -> 10 entries: 1; 2 4; 3 6 9; 4 8 12 16 */
    if (!(table[0] == 1 && table[1] == 2 && table[2] == 4 && table[3] == 3
          && table[4] == 6 && table[5] == 9 && table[9] == 16))
        fail = 1;
    printf("LAT l1_times_table cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "l1_times_table: FAIL\n" : "l1_times_table: PASS\n");
    return fail;
}
