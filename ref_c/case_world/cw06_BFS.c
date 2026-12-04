/* ============================================================================
 * File: cw06_BFS.c
 * Description:
 *     Breadth-first search on a CSR directed graph in int32.
 *     start must satisfy 0 <= start < n; invalid n or start sets *order_n = 0.
 * Revision:
 *     r0p0: Integer reference. 2026/10/04
 *     r0p1: Standalone clean C with cyclic/disconnected graph selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>
#include <stdlib.h>

void BFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start,
         int32_t *order, int32_t *order_n)
{
    int32_t *visited;
    int32_t *queue;
    int32_t qh = 0, qt = 0, cnt = 0;
    int32_t u, e;

    *order_n = 0;
    if (n <= 0 || start < 0 || start >= n) {
        return;
    }
    visited = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    queue = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!visited || !queue) {
        free(visited);
        free(queue);
        return;
    }

    visited[start] = 1;
    queue[qt++] = start;
    while (qh < qt) {
        u = queue[qh++];
        order[cnt++] = u;
        for (e = offsets[u]; e < offsets[u + 1]; ++e) {
            int32_t v = edges[e];
            if (v >= 0 && v < n && !visited[v]) {
                visited[v] = 1;
                queue[qt++] = v;
            }
        }
    }
    *order_n = cnt;
    free(visited);
    free(queue);
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    /* 6-node graph with cycle (3->0) and unreachable node 5. */
    const int32_t offsets[7] = {0, 2, 4, 5, 7, 7, 7};
    const int32_t edges[7] = {1, 2, 3, 4, 3, 0, 4};
    const int32_t exp[5] = {0, 1, 2, 3, 4};
    int32_t order[6], on = 0;
    int i;
    int fail = 0;

    BFS(6, offsets, edges, 0, order, &on);
    if (on != 5) {
        fail = 1;
    } else {
        for (i = 0; i < 5; ++i) {
            if (order[i] != exp[i]) fail = 1;
        }
    }

    printf("BFS(int32, 6-node): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
