/* ============================================================================
 * File: cw35_bitplane_compression.c
 * Description:
 *     Bit-Plane Compression (BPC) Delta-BitPlane-XOR (DBX) stage in int32/uint32.
 *     Supports 1 <= n <= 32 words and 1 <= nplane <= 32 bit-planes (parameterized).
 * Revision:
 *     r0p0: Fixed N=4, BPC_NPLANE=4 reference.
 *     r0p1: Parameterize nplane with bounds checks; standalone clean C selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void bpc_dbx_planes(const int32_t *x, int32_t n, int32_t nplane, uint32_t *dbx_out)
{
    int32_t d[32];
    uint32_t bp[32];
    int32_t i, p;

    if (n <= 0 || n > 32 || nplane <= 0 || nplane > 32) {
        return;
    }
    d[0] = x[0];
    for (i = 1; i < n; ++i) {
        d[i] = (int32_t)((uint32_t)x[i] - (uint32_t)x[i - 1]);
    }
    for (p = 0; p < nplane; ++p) {
        uint32_t v = 0;
        for (i = 0; i < n; ++i) {
            if (((uint32_t)d[i] >> p) & 1u) {
                v |= (1u << i);
            }
        }
        bp[p] = v;
    }
    dbx_out[nplane - 1] = bp[nplane - 1];
    for (p = nplane - 2; p >= 0; --p) {
        dbx_out[p] = bp[p] ^ bp[p + 1];
    }
}

void bpc_dbx_stats(const int32_t *x, int32_t n, int32_t nplane, int32_t *nzero, int32_t *xor_acc)
{
    uint32_t dbx[32];
    int32_t p;
    int32_t nz = 0;
    uint32_t xa = 0;

    if (n <= 0 || n > 32 || nplane <= 0 || nplane > 32) {
        *nzero = 0;
        *xor_acc = 0;
        return;
    }
    bpc_dbx_planes(x, n, nplane, dbx);
    for (p = 0; p < nplane; ++p) {
        if (dbx[p] == 0u) {
            nz++;
        }
        xa ^= dbx[p];
    }
    *nzero = nz;
    *xor_acc = (int32_t)xa;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t x0[4] = {8, 9, 10, 11};
    const int32_t x1[8] = {100, 101, 102, 103, 104, 105, 106, 107};
    uint32_t dbx[32];
    int32_t nzero = -1, xacc = -1;
    int fail = 0;

    bpc_dbx_planes(x0, 4, 4, dbx);
    bpc_dbx_stats(x0, 4, 4, &nzero, &xacc);
    if (!(dbx[3] == 1u && dbx[2] == 1u && dbx[1] == 0u && dbx[0] == 14u)) fail = 1;
    if (!(nzero == 1 && xacc == 14)) fail = 1;

    /* 8 words, full 32 planes: d = {100, 1, 1, 1, 1, 1, 1, 1} -> high planes [7..31] all zero. */
    bpc_dbx_planes(x1, 8, 32, dbx);
    bpc_dbx_stats(x1, 8, 32, &nzero, &xacc);
    if (dbx[31] != 0u || nzero < 25) fail = 1;

    printf("bitplane_compression(int32, 4-plane & 32-plane): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
