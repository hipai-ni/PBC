#include "cw_int.h"

/* 4x4 Gaussian elimination, truncating integer division (solve3-style). */
int32_t gaussian_elim4(int32_t A[4][4], int32_t b[4], int32_t x[4])
{
    int32_t M[4][5];
    int32_t i, j, k, piv, diag, f;

    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++)
            M[i][j] = A[i][j];
        M[i][4] = b[i];
    }
    for (k = 0; k < 4; k++) {
        piv = k;
        for (i = k + 1; i < 4; i++) {
            int32_t ai = M[i][k] < 0 ? -M[i][k] : M[i][k];
            int32_t ap = M[piv][k] < 0 ? -M[piv][k] : M[piv][k];
            if (ai > ap)
                piv = i;
        }
        if (M[piv][k] == 0)
            return -1;
        if (piv != k) {
            for (j = k; j < 5; j++) {
                int32_t t = M[k][j];
                M[k][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        diag = M[k][k];
        for (j = k; j < 5; j++)
            M[k][j] = cw_sat32((int64_t)M[k][j] / diag);
        for (i = 0; i < 4; i++) {
            if (i == k)
                continue;
            f = M[i][k];
            for (j = k; j < 5; j++)
                M[i][j] = cw_sat32((int64_t)M[i][j] - (int64_t)f * M[k][j]);
        }
    }
    for (i = 0; i < 4; i++)
        x[i] = M[i][4];
    return 0;
}

#include <stdio.h>
#include <stdint.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t A[4][4] = {
        {1, 0, 0, 0},
        {0, 1, 0, 0},
        {0, 0, 1, 0},
        {0, 0, 0, 1},
    };
    int32_t b[4] = {1, 2, 3, 4};
    int32_t x[4];
    int32_t i, fail = 0;
    uint64_t t0, t1;

    t0 = perf_monitor_start();
    if (gaussian_elim4(A, b, x) != 0)
        fail = 1;
    t1 = perf_monitor_end();
    for (i = 0; i < 4; i++) {
        if (x[i] != i + 1)
            fail = 1;
    }
    printf("EXPECT=");
    for (i = 0; i < 4; i++)
        printf("%s%d", i ? "," : "", x[i]);
    printf("\n");
    printf("LAT gaussian_elim cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "gaussian_elim: FAIL\n" : "gaussian_elim: PASS\n");
    return fail;
}
