#include "cw_int.h"

/* int32 top-k. method 0 = multipass, method 1 = min-heap.
 * Empty input or k<=0 writes nothing. Caller owns idx_out and val_out.
 */

static void topk_multipass(const int32_t *x, int32_t n, int32_t k,
                           int32_t *idx_out, int32_t *val_out)
{
    int32_t i, t;
    uint8_t *used = (uint8_t *)calloc((size_t)n, 1);

    for (t = 0; t < k; t++) {
        int32_t best = -1;
        int32_t best_v = (int32_t)(-2147483647 - 1);
        int32_t have = 0;
        for (i = 0; i < n; i++) {
            if (!used[i] && (!have || x[i] > best_v)) {
                best_v = x[i];
                best = i;
                have = 1;
            }
        }
        if (best < 0)
            break;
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

    for (i = 0; i < n; i++) {
        if (hn < k) {
            hv[hn] = x[i];
            hi[hn] = i;
            {
                int32_t c = hn++;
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
    if (method == 0)
        topk_multipass(x, n, k, idx_out, val_out);
    else
        topk_heapsort(x, n, k, idx_out, val_out);
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t x[5] = {1, 5, 3, 4, 2};
    int32_t idx[2], val[2], idx2[2], val2[2];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    topk(x, 5, 2, 0, idx, val);
    topk(x, 5, 2, 1, idx2, val2);
    t1 = perf_monitor_end();
    if (!(idx[0] == 1 && val[0] == 5 && idx[1] == 3 && val[1] == 4
          && idx2[0] == 1 && val2[0] == 5 && idx2[1] == 3 && val2[1] == 4))
        fail = 1;
    printf("LAT topk cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "topk: FAIL\n" : "topk: PASS\n");
    return fail;
}
