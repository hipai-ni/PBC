#include "cw_int.h"

/* CSR BFS. n, offsets, edges, start are already integers.
 * visited/queue are heap buffers of length n. start must be in range.
 */
void BFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start,
         int32_t *order, int32_t *order_n)
{
    int32_t *visited = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t qh = 0, qt = 0, cnt = 0;
    int32_t u, e;

    visited[start] = 1;
    queue[qt++] = start;
    while (qh < qt) {
        u = queue[qh++];
        order[cnt++] = u;
        for (e = offsets[u]; e < offsets[u + 1]; e++) {
            int32_t v = edges[e];
            if (!visited[v]) {
                visited[v] = 1;
                queue[qt++] = v;
            }
        }
    }
    *order_n = cnt;
    free(visited);
    free(queue);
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
    BFS(4, offsets, edges, 0, order, &on);
    t1 = perf_monitor_end();
    if (!(on == 4 && order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3))
        fail = 1;
    printf("LAT BFS cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "BFS: FAIL\n" : "BFS: PASS\n");
    return fail;
}
