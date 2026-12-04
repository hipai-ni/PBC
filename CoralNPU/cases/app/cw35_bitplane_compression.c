#include "cw_int.h"

/* NVIDIA BPC DBX first image (ISCA 2016 Kim/Sullivan/Choukse/Erez).
 * N=4, planes 0..3 (IRAM-limited first image). Delta -> BitPlane -> XOR.
 */

#define BPC_NPLANE 4

void bpc_dbx_planes(const int32_t *x, int32_t n, uint32_t *dbx_out)
{
    int32_t d[8];
    int32_t i, p;
    uint32_t bp[8];

    d[0] = x[0];
    for (i = 1; i < n; i++)
        d[i] = x[i] - x[i - 1];

    for (p = 0; p < BPC_NPLANE; p++) {
        uint32_t v = 0;
        for (i = 0; i < n; i++) {
            if (((uint32_t)d[i] >> p) & 1u)
                v |= (1u << i);
        }
        bp[p] = v;
    }

    dbx_out[BPC_NPLANE - 1] = bp[BPC_NPLANE - 1];
    for (p = BPC_NPLANE - 2; p >= 0; p--)
        dbx_out[p] = bp[p] ^ bp[p + 1];
}

void bpc_dbx_stats(const int32_t *x, int32_t n, int32_t *nzero, int32_t *xor_acc)
{
    uint32_t dbx[8];
    int32_t p, nz;
    uint32_t xa;
    bpc_dbx_planes(x, n, dbx);
    nz = 0;
    xa = 0;
    for (p = 0; p < BPC_NPLANE; p++) {
        if (dbx[p] == 0)
            nz++;
        xa ^= dbx[p];
    }
    *nzero = nz;
    *xor_acc = (int32_t)xa;
}

#include <stdio.h>
#include <stdint.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[4] = {8, 9, 10, 11};
    uint32_t dbx[8];
    int32_t nzero, xacc;
    uint64_t t0, t1;
    int fail = 0;
    int p;

    t0 = perf_monitor_start();
    bpc_dbx_planes(x, 4, dbx);
    bpc_dbx_stats(x, 4, &nzero, &xacc);
    t1 = perf_monitor_end();

    /* TX order on chip: dbx[3]..dbx[0] */
    if (!(dbx[3] == 1 && dbx[2] == 1 && dbx[1] == 0 && dbx[0] == 14))
        fail = 1;
    if (!(nzero == 1 && xacc == 14))
        fail = 1;

    printf("LAT bpc_dbx cycles=%u\n", (unsigned)(t1 - t0));
    printf("dbx:");
    for (p = BPC_NPLANE - 1; p >= 0; p--)
        printf(" %u", (unsigned)dbx[p]);
    printf("\n");
    printf("nzero=%d xor=%d\n", nzero, xacc);
    printf(fail ? "bitplane_compression: FAIL\n" : "bitplane_compression: PASS\n");
    return fail;
}
