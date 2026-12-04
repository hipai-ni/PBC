#include "cw_int.h"

/* Ventus-aligned 4x4 matrix add, row-major flatten 16. */
void matadd(const int32_t *A, const int32_t *B, int32_t *C, int32_t n)
{
    int32_t i;
    for (i = 0; i < n; i++)
        C[i] = cw_add32(A[i], B[i]);
}

#include <stdio.h>
#include <stdint.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t A[16], B[16], C[16];
    int32_t i, fail = 0;
    uint64_t t0, t1;

    for (i = 0; i < 16; i++) {
        A[i] = i;
        B[i] = 1;
    }
    t0 = perf_monitor_start();
    matadd(A, B, C, 16);
    t1 = perf_monitor_end();
    for (i = 0; i < 16; i++) {
        if (C[i] != i + 1)
            fail = 1;
    }
    printf("EXPECT=");
    for (i = 0; i < 16; i++)
        printf("%s%d", i ? "," : "", C[i]);
    printf("\n");
    printf("LAT matadd cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "matadd: FAIL\n" : "matadd: PASS\n");
    return fail;
}
