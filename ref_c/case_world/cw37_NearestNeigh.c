/* ============================================================================
 * File: cw37_NearestNeigh.c
 * Description:
 *     2D k-nearest-neighbors by squared Euclidean distance in int32 (32-bit wrap):
 *         d = (px[i] - qx)^2 + (py[i] - qy)^2
 *     Ties keep smaller point index. Supports 0 <= n <= NN_MAX_N, clamps k to n.
 * Revision:
 *     r0p0: Ventus-aligned N=19, K=5 reference (missing k>n guard). 2026/11/17
 *     r0p1: Fix best_i < 0 / k > n bounds, remove private headers, standalone clean C. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

#define NN_MAX_N 64

int32_t nn_topk(const int32_t *px, const int32_t *py, int32_t n,
                int32_t qx, int32_t qy, int32_t k, int32_t *out_idx)
{
    uint8_t used[NN_MAX_N];
    int32_t pass, i;
    int32_t emitted = 0;

    if (n <= 0 || k <= 0) {
        return 0;
    }
    if (n > NN_MAX_N) {
        n = NN_MAX_N;
    }
    if (k > n) {
        k = n;
    }
    for (i = 0; i < n; ++i) {
        used[i] = 0;
    }
    for (pass = 0; pass < k; ++pass) {
        int32_t best_i = -1;
        int32_t best_d = 0;
        for (i = 0; i < n; ++i) {
            uint32_t dx, dy;
            int32_t d;
            if (used[i]) {
                continue;
            }
            dx = (uint32_t)px[i] - (uint32_t)qx;
            dy = (uint32_t)py[i] - (uint32_t)qy;
            d = (int32_t)(dx * dx + dy * dy);
            if (best_i < 0 || d < best_d || (d == best_d && i < best_i)) {
                best_d = d;
                best_i = i;
            }
        }
        if (best_i < 0) {
            break;
        }
        used[best_i] = 1;
        out_idx[emitted++] = best_i;
    }
    return emitted;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t px[19] = {
        10, 3, 1, 7, 2, 5, 0, 8, 4, 9, 6, 11, 12, 13, 14, 15, 16, 17, 18
    };
    const int32_t py[19] = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const int32_t expect[5] = {6, 2, 4, 1, 8};
    int32_t out[19];
    int32_t i, cnt;
    int fail = 0;

    cnt = nn_topk(px, py, 19, 0, 0, 5, out);
    if (cnt != 5) fail = 1;
    for (i = 0; i < 5; ++i) {
        if (out[i] != expect[i]) fail = 1;
    }

    /* k > n clamp must not write out of bounds. */
    cnt = nn_topk(px, py, 4, 2, 0, 10, out);
    if (!(cnt == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 0)) {
        fail = 1;
    }

    printf("NearestNeigh(int32, n=19 k=5 & k>n): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
