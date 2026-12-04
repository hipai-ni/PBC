/* ============================================================================
 * File: cw05_topk.c
 * Description:
 *     Signed int32 top-k largest selection.
 *     method == 0: multipass scan (ties keep smaller index).
 *     method != 0: min-heap selection (descending output).
 *     n <= 0 or k <= 0 writes nothing. k > n is clamped to n.
 * Revision:
 *     r0p0: Integer reference. 2026/10/04
 *     r0p1: Standalone clean C with negative/extreme/tie selftest. 2026/11/26
 * ============================================================================ */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

static void topk_multipass(const int32_t *x, int32_t n, int32_t k,
                           int32_t *idx_out, int32_t *val_out)
{
    int32_t i, t;
    uint8_t *used = (uint8_t *)calloc((size_t)n, 1);
    if (!used) {
        return;
    }
    for (t = 0; t < k; ++t) {
        int32_t best = -1;
        int32_t best_v = INT32_MIN;
        int32_t have = 0;
        for (i = 0; i < n; ++i) {
            if (!used[i] && (!have || x[i] > best_v)) {
                best_v = x[i];
                best = i;
                have = 1;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1;
        idx_out[t] = best;
        val_out[t] = best_v;
    }
    free(used);
}

static void heap_sift_down(int32_t *hv, int32_t *hi, int32_t heap_n, int32_t root)
{
    for (;;) {
        int32_t l = 2 * root + 1;
        int32_t r = l + 1;
        int32_t smallest = root;
        if (l < heap_n && hv[l] < hv[smallest]) smallest = l;
        if (r < heap_n && hv[r] < hv[smallest]) smallest = r;
        if (smallest == root) break;
        {
            int32_t tv = hv[root];
            int32_t ti = hi[root];
            hv[root] = hv[smallest];
            hi[root] = hi[smallest];
            hv[smallest] = tv;
            hi[smallest] = ti;
        }
        root = smallest;
    }
}

static void topk_heapsort(const int32_t *x, int32_t n, int32_t k,
                          int32_t *idx_out, int32_t *val_out)
{
    int32_t i;
    int32_t *hv = (int32_t *)malloc((size_t)k * sizeof(int32_t));
    int32_t *hi = (int32_t *)malloc((size_t)k * sizeof(int32_t));
    int32_t hn = 0;

    if (!hv || !hi) {
        free(hv);
        free(hi);
        return;
    }
    for (i = 0; i < n; ++i) {
        if (hn < k) {
            int32_t c = hn++;
            hv[c] = x[i];
            hi[c] = i;
            while (c > 0) {
                int32_t p = (c - 1) / 2;
                if (hv[p] <= hv[c]) break;
                {
                    int32_t tv = hv[p];
                    int32_t ti = hi[p];
                    hv[p] = hv[c];
                    hi[p] = hi[c];
                    hv[c] = tv;
                    hi[c] = ti;
                }
                c = p;
            }
        } else if (x[i] > hv[0]) {
            hv[0] = x[i];
            hi[0] = i;
            heap_sift_down(hv, hi, hn, 0);
        }
    }
    while (hn > 0) {
        val_out[hn - 1] = hv[0];
        idx_out[hn - 1] = hi[0];
        hn--;
        if (hn > 0) {
            hv[0] = hv[hn];
            hi[0] = hi[hn];
            heap_sift_down(hv, hi, hn, 0);
        }
    }
    free(hv);
    free(hi);
}

void topk(const int32_t *x, int32_t n, int32_t k, int32_t method,
          int32_t *idx_out, int32_t *val_out)
{
    if (k > n) k = n;
    if (k <= 0 || n <= 0) return;
    if (method == 0) {
        topk_multipass(x, n, k, idx_out, val_out);
    } else {
        topk_heapsort(x, n, k, idx_out, val_out);
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const int32_t x[10] = {-10, 5, INT32_MIN, 12, 5, 0, INT32_MAX, -3, 12, 8};
    int32_t idx0[4], val0[4], idx1[4], val1[4];
    const int32_t exp_v[4] = {INT32_MAX, 12, 12, 8};
    const int32_t exp_i0[4] = {6, 3, 8, 9};
    int i;
    int fail = 0;

    topk(x, 10, 4, 0, idx0, val0);
    topk(x, 10, 4, 1, idx1, val1);
    for (i = 0; i < 4; ++i) {
        if (val0[i] != exp_v[i] || idx0[i] != exp_i0[i]) fail = 1;
        if (val1[i] != exp_v[i] || x[idx1[i]] != val1[i]) fail = 1;
    }

    printf("topk(int32, multipass+heap): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
