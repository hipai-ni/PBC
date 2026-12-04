#include "cw_int.h"

/* Ventus NearestNeigh: N points, k nearest indices by dist=dx*dx+dy*dy. */
#define NN_N 19
#define NN_K 5

#include <riscv_vector.h>
static void nn_topk(const int32_t *px, const int32_t *py, int32_t n,
                    int32_t qx, int32_t qy, int32_t k, int32_t *out_idx)
{
    int32_t dist[NN_N];
    int32_t used[NN_N];
    int32_t pass, i, best_i, best_d;

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t x = __riscv_vle32_v_i32m4(px + i, vl);
        vint32m4_t y = __riscv_vle32_v_i32m4(py + i, vl);
        vint32m4_t dx = __riscv_vsub_vx_i32m4(x, qx, vl);
        vint32m4_t dy = __riscv_vsub_vx_i32m4(y, qy, vl);
        vint32m4_t d = __riscv_vmul_vv_i32m4(dx, dx, vl);
        d = __riscv_vmacc_vv_i32m4(d, dy, dy, vl);
        __riscv_vse32_v_i32m4(dist + i, d, vl);
        i += (int)vl;
    }
    for (i = 0; i < n; i++)
        used[i] = 0;
    for (pass = 0; pass < k; pass++) {
        best_i = -1;
        best_d = 0;
        for (i = 0; i < n; i++) {
            if (used[i])
                continue;
            if (best_i < 0 || dist[i] < best_d || (dist[i] == best_d && i < best_i)) {
                best_d = dist[i];
                best_i = i;
            }
        }
        used[best_i] = 1;
        out_idx[pass] = best_i;
    }
}


#include <stdio.h>
#include <stdint.h>
#include "perf_monitor.h"

int main(void)
{
    /* Mixed x so index order != dist order; y=0. */
    int32_t px[NN_N] = {
        10, 3, 1, 7, 2, 5, 0, 8, 4, 9, 6, 11, 12, 13, 14, 15, 16, 17, 18
    };
    int32_t py[NN_N] = {0};
    int32_t out[NN_K];
    int32_t i, fail = 0;
    int32_t expect[NN_K] = {6, 2, 4, 1, 8};
    uint64_t t0, t1;

    for (i = 1; i < NN_N; i++)
        py[i] = 0;

    t0 = perf_monitor_start();
    nn_topk(px, py, NN_N, 0, 0, NN_K, out);
    t1 = perf_monitor_end();
    for (i = 0; i < NN_K; i++) {
        if (out[i] != expect[i])
            fail = 1;
    }
    printf("EXPECT=");
    for (i = 0; i < NN_K; i++)
        printf("%s%d", i ? "," : "", out[i]);
    printf("\n");
    printf("LAT NearestNeigh cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "NearestNeigh: FAIL\n" : "NearestNeigh: PASS\n");
    return fail;
}
