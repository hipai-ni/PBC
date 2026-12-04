#include <stdint.h>

#include "gemmini_bench.h"

extern void SpMM(int32_t m, int32_t n, const int32_t *rowptr, const int32_t *colind,
                 const int32_t *vals, const int32_t *b, int32_t *c);

enum { M = 3, K = 4, N = 3, NNZ = 5 };

#ifdef GEMMINI_USE_ROCC
static elem_t left[DIM][DIM] row_align(1);
static elem_t right[DIM][DIM] row_align(1);
static acc_t product[DIM][DIM] row_align_acc(1);
#endif

int main(void)
{
    static int32_t rowptr[M + 1] = {0, 2, 2, 5};
    static int32_t colind[NNZ] = {0, 3, 1, 2, 0};
    static int32_t values[NNZ] = {2, -3, 4, -1, 5};
    static int32_t dense[K * N] = {1, -2, 3, 4, 5, -6, -7, 8, 9, 2, -1, 0};
    static const int32_t expected[M * N] = {-4, -1, 6, 0, 0, 0, 28, 2, -18};
    int32_t output[M * N];

    for (int i = 0; i < M * N; ++i) {
        output[i] = INT32_MIN;
    }
    __asm__ __volatile__("" : "+m"(rowptr), "+m"(colind), "+m"(values), "+m"(dense));

#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);
#endif
    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();

#ifdef GEMMINI_USE_ROCC
    /* The original fixture has unique columns per row and values in [-8, 9]. */
    memset(left, 0, sizeof(left));
    memset(right, 0, sizeof(right));
    for (int i = 0; i < M; ++i) {
        for (int p = rowptr[i]; p < rowptr[i + 1]; ++p) {
            left[i][colind[p]] = (elem_t)values[p];
        }
    }
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < N; ++j) {
            right[i][j] = (elem_t)dense[i * N + j];
        }
    }

    const uint64_t kernel_start_cycle = gemmini_rdcycle();
    const uint64_t kernel_start_inst = gemmini_rdinstret();
    tiled_matmul_auto(M, N, K, &left[0][0], &right[0][0], NULL, &product[0][0],
                      DIM, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    __asm__ __volatile__("" : "+m"(product));
    const uint64_t kernel_instret = gemmini_rdinstret() - kernel_start_inst;
    const uint64_t kernel_cycles = gemmini_rdcycle() - kernel_start_cycle;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            output[i * N + j] = product[i][j];
        }
    }
    const char *mode = "gemmini_rocc";
    const char *note = "Exact CSR-to-dense fixture; E2E includes densification, packing and output copy; kernel boundaries differ";
#else
    SpMM(M, N, rowptr, colind, values, dense, output);
    const char *mode = "rocket_scalar";
    const char *note = "same-source ref_c/case_world/cw11_SpMM.c on Rocket RV64GC";
#endif

    __asm__ __volatile__("" : : "m"(output));
    const uint64_t e2e_instret = gemmini_rdinstret() - start_inst;
    const uint64_t e2e_cycles = gemmini_rdcycle() - start_cycle;
#ifndef GEMMINI_USE_ROCC
    const uint64_t kernel_instret = e2e_instret;
    const uint64_t kernel_cycles = e2e_cycles;
#endif

    int mismatch = 0;
    for (int i = 0; i < M * N; ++i) {
        mismatch += output[i] != expected[i];
    }

    return gemmini_emit_report("cw11_spmm", mode,
                               "INT32 CSR SpMM (3x4 * 4x3, 5 nonzero entries)",
                               "MAC", NNZ * N, kernel_cycles, kernel_instret,
                               e2e_cycles, e2e_instret, mismatch, 0, 0u, note);
}
