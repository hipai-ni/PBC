#include <stdint.h>

#include "gemmini_bench.h"

extern void CORDIC(int32_t angle, int32_t *sin_out, int32_t *cos_out, int32_t *atan_out);

enum { ANGLES = 2 };

int main(void)
{
    static const int32_t angles[ANGLES] = {0, 8192};
    /* Fixed-point sine, cosine and atan2 for the first default pair. */
    static const int32_t expected[ANGLES][3] = {{1, 32770, 0}, {23172, 23169, 8192}};
    int32_t output[ANGLES][3] = {{-1, -1, -1}, {-1, -1, -1}};

    const uint64_t start_cycle = gemmini_rdcycle();
    const uint64_t start_inst = gemmini_rdinstret();
    for (int i = 0; i < ANGLES; ++i) {
        CORDIC(angles[i], &output[i][0], &output[i][1], &output[i][2]);
    }
    const uint64_t end_inst = gemmini_rdinstret();
    const uint64_t end_cycle = gemmini_rdcycle();

    int mismatch = 0;
    for (int i = 0; i < ANGLES; ++i) {
        for (int j = 0; j < 3; ++j) {
            mismatch += output[i][j] != expected[i][j];
        }
    }

    const uint64_t cycles = end_cycle - start_cycle;
    const uint64_t instret = end_inst - start_inst;
    return gemmini_emit_report("cw09_cordic", "rocket_scalar",
                               "Q15 CORDIC (2 angles, 2 phases, 16 iterations each)",
                               "iteration", ANGLES * 2 * 16, cycles, instret, cycles, instret,
                               mismatch, 0, 0u,
                               "same-source ref_c/case_world/cw09_CORDIC.c on Rocket RV64GC");
}
