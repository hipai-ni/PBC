#include <stdint.h>

#include "gemmini_bench.h"

extern void SpMV(int32_t nrows, const int32_t *rowptr, const int32_t *colind,
                 const int32_t *vals, const int32_t *x, int32_t *y);

enum { ROWS = 4, COLS = 5, NNZ = 8 };

static int32_t rowptr[ROWS + 1] = {0, 3, 5, 5, 8};
static int32_t colind[NNZ] = {4, 0, 2, 1, 3, 2, 0, 4};
static int32_t values[NNZ] = {-2, 3, 5, -4, 6, 7, -1, 2};
static int32_t input[COLS] = {10, -3, 4, 2, -5};
static const int32_t expected[ROWS] = {60, 24, 0, 8};
static int32_t output[ROWS] = {-1, -1, -1, -1};

#ifdef GEMMINI_USE_ROCC
static elem_t matrix[DIM][DIM] row_align(1);
static elem_t vector[DIM][DIM] row_align(1);
static acc_t result[DIM][DIM] row_align_acc(1);
#endif

int main(void)
{
    /* The fixed fixture remains runtime data for the timed CSR packing. */
    __asm__ __volatile__("" : "+m"(rowptr), "+m"(colind), "+m"(values), "+m"(input));
#ifdef GEMMINI_USE_ROCC
    gemmini_flush(0);
#endif

    const uint64_t e2e_start_cycle = gemmini_rdcycle();
    const uint64_t e2e_start_inst = gemmini_rdinstret();
#ifdef GEMMINI_USE_ROCC
    memset(matrix, 0, sizeof(matrix));
    memset(vector, 0, sizeof(vector));

    /* Each fixture row has unique column indices. All values fit in INT8. */
    for (int i = 0; i < ROWS; ++i) {
        for (int k = rowptr[i]; k < rowptr[i + 1]; ++k) {
            matrix[i][colind[k]] = (elem_t)values[k];
        }
    }
    for (int j = 0; j < COLS; ++j) {
        vector[j][0] = (elem_t)input[j];
    }

    const uint64_t kernel_start_cycle = gemmini_rdcycle();
    const uint64_t kernel_start_inst = gemmini_rdinstret();
    tiled_matmul_auto(ROWS, 1, COLS,
                      &matrix[0][0], &vector[0][0], NULL, &result[0][0],
                      DIM, DIM, DIM, DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    const uint64_t kernel_end_inst = gemmini_rdinstret();
    const uint64_t kernel_end_cycle = gemmini_rdcycle();

    for (int i = 0; i < ROWS; ++i) {
        output[i] = result[i][0];
    }
#else
    SpMV(ROWS, rowptr, colind, values, input, output);
#endif
    __asm__ __volatile__("" : : "m"(output));
    const uint64_t e2e_end_inst = gemmini_rdinstret();
    const uint64_t e2e_end_cycle = gemmini_rdcycle();
    const uint64_t e2e_cycles = e2e_end_cycle - e2e_start_cycle;
    const uint64_t e2e_instret = e2e_end_inst - e2e_start_inst;

#ifdef GEMMINI_USE_ROCC
    const char *mode = "gemmini_rocc";
    const char *note = "Exact CSR to dense INT8 GEMV with full INT32 output; kernel counts the fenced matmul";
    const uint64_t kernel_cycles = kernel_end_cycle - kernel_start_cycle;
    const uint64_t kernel_instret = kernel_end_inst - kernel_start_inst;
#else
    const char *mode = "rocket_scalar";
    const char *note = "same-source ref_c/case_world/cw10_SpMV.c on Rocket RV64GC";
    const uint64_t kernel_cycles = e2e_cycles;
    const uint64_t kernel_instret = e2e_instret;
#endif

    int mismatch = 0;
    for (int i = 0; i < ROWS; ++i) {
        mismatch += output[i] != expected[i];
    }
    return gemmini_emit_report("cw10_spmv", mode,
                               "INT32 CSR SpMV (4x5, 8 nonzero entries)",
                               "product", NNZ, kernel_cycles, kernel_instret,
                               e2e_cycles, e2e_instret, mismatch, 0, 0u, note);
}
