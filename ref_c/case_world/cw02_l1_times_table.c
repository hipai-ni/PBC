/* ============================================================================
 * File: cw02_l1_times_table.c
 * Description:
 *     Triangular multiplication table in int32: i = 1..n, j = 1..i, append i*j.
 *     n <= 0 writes nothing. Caller provides n*(n+1)/2 entries and ensures no overflow.
 * Revision:
 *     r0p0: Add case-local integer C reference. 2026/09/15
 *     r0p1: Standalone clean C with 9x9 and empty selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void times_table(int32_t n, int32_t *table)
{
    int32_t index = 0;
    int32_t i, j;
    if (n <= 0) {
        return;
    }
    for (i = 1; i <= n; ++i) {
        for (j = 1; j <= i; ++j) {
            table[index++] = (int32_t)((uint32_t)i * (uint32_t)j);
        }
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    int32_t table[45];
    int32_t idx = 0;
    int32_t i, j;
    int fail = 0;

    times_table(9, table);
    for (i = 1; i <= 9; ++i) {
        for (j = 1; j <= i; ++j) {
            if (table[idx++] != i * j) {
                fail = 1;
            }
        }
    }
    {
        int32_t guard = -99;
        times_table(0, &guard);
        if (guard != -99) fail = 1;
    }

    printf("times_table(int32, n=9): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
