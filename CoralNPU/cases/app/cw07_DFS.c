#include "cw_int.h"

static void dfs_rec(int32_t u, const int32_t *offsets, const int32_t *edges,
                    int32_t *visited, int32_t *order, int32_t *cnt)
{
    int32_t e;
    visited[u] = 1;
    order[(*cnt)++] = u;
    for (e = offsets[u]; e < offsets[u + 1]; e++) {
        int32_t v = edges[e];
        if (!visited[v])
            dfs_rec(v, offsets, edges, visited, order, cnt);
    }
}

/* CSR DFS, recursive. visited is a heap buffer of length n. */
void DFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start,
         int32_t *order, int32_t *order_n)
{
    int32_t *visited = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    int32_t cnt = 0;
    dfs_rec(start, offsets, edges, visited, order, &cnt);
    *order_n = cnt;
    free(visited);
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t offsets[5] = {0, 2, 3, 4, 4};
    int32_t edges[4] = {1, 2, 3, 3};
    int32_t order[4], on = 0;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    DFS(4, offsets, edges, 0, order, &on);
    t1 = perf_monitor_end();
    if (!(on == 4 && order[0] == 0 && order[1] == 1 && order[2] == 3 && order[3] == 2))
        fail = 1;
    printf("LAT DFS cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "DFS: FAIL\n" : "DFS: PASS\n");
    return fail;
}
