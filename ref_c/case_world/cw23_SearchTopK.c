/* ============================================================================
 * File: cw23_SearchTopK.c
 * Description:
 *     Per-row signed int32 top-k largest selection by repeated scan.
 *     Ties keep the smaller column index. k > cols is clamped to cols.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean int32 C with multi-row negative/tie selftest. 2026/11/26
 * ============================================================================ */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

void SearchTopK(const int32_t *scores, int32_t rows, int32_t cols, int32_t k,
                int32_t *idx_out, int32_t *val_out)
{
    int32_t r, t, i;
    uint8_t *used;

    if (k > cols) k = cols;
    if (k <= 0 || rows <= 0 || cols <= 0) {
        return;
    }
    used = (uint8_t *)malloc((size_t)cols);
    if (!used) {
        return;
    }
    for (r = 0; r < rows; ++r) {
        const int32_t *row = scores + r * cols;
        for (i = 0; i < cols; ++i) {
            used[i] = 0;
        }
        for (t = 0; t < k; ++t) {
            int32_t best = -1;
            int32_t best_v = INT32_MIN;
            int32_t have = 0;
            for (i = 0; i < cols; ++i) {
                if (!used[i] && (!have || row[i] > best_v)) {
                    best_v = row[i];
                    best = i;
                    have = 1;
                }
            }
            if (best < 0) {
                break;
            }
            used[best] = 1;
            idx_out[r * k + t] = best;
            val_out[r * k + t] = best_v;
        }
    }
    free(used);
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t scores[12] = {
        -5, 10, 10, -2, 7, 3,
        INT32_MIN, -100, -1, -1, -50, -2
    };
    const int32_t exp_i[6] = {1, 2, 4, 2, 3, 5};
    const int32_t exp_v[6] = {10, 10, 7, -1, -1, -2};
    int32_t idx[6], val[6];
    int i;
    int fail = 0;

    SearchTopK(scores, 2, 6, 3, idx, val);
    for (i = 0; i < 6; ++i) {
        if (idx[i] != exp_i[i] || val[i] != exp_v[i]) fail = 1;
    }

    printf("SearchTopK(int32, 2x6 top3): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
