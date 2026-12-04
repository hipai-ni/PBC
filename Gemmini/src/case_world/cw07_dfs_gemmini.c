#include <stdint.h>

#include "gemmini_bench.h"

extern void DFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start,
                int32_t *order, int32_t *order_n);

enum { VERTICES = 4, EDGES = 4 };

int main(void)
{
    static const int32_t offsets[VERTICES + 1] = {0, 2, 3, 4, 4};
    static const int32_t edges[EDGES] = {1, 2, 3, 3};
    static const int32_t expected[VERTICES] = {0, 1, 3, 2};
    int32_t order[VERTICES] = {-1, -1, -1, -1};
    int32_t count = -1;

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    DFS(VERTICES, offsets, edges, 0, order, &count);
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = count != VERTICES;
    for (int i = 0; i < VERTICES; ++i) {
        mismatch += order[i] != expected[i];
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw07_dfs", "rocket_scalar",
                               "INT32 CSR DFS (4 vertices, 4 edges, start=0)",
                               "edge", EDGES, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw07_DFS.c on Rocket RV64GC");
}
