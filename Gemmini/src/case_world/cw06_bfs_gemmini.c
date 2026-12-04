#include <stdint.h>

#include "gemmini_bench.h"

extern void BFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start,
                int32_t *order, int32_t *order_n);

enum { VERTICES = 6, EDGES = 7 };

int main(void)
{
    static const int32_t offsets[VERTICES + 1] = {0, 2, 4, 5, 7, 7, 7};
    static const int32_t edges[EDGES] = {1, 2, 3, 4, 3, 0, 4};
    static const int32_t expected[VERTICES] = {0, 1, 2, 3, 4, -1};
    int32_t order[VERTICES] = {-1, -1, -1, -1, -1, -1};
    int32_t count = -1;

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    BFS(VERTICES, offsets, edges, 0, order, &count);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = count != 5;
    for (int i = 0; i < VERTICES; ++i) {
        mismatch += order[i] != expected[i];
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw06_bfs", "rocket_scalar",
                               "INT32 CSR BFS (6 vertices, 7 edges, start=0)",
                               "edge", EDGES, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw06_BFS.c on Rocket RV64GC");
}
