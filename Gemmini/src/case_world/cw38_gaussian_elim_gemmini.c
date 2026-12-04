#include "gemmini_bench.h"

extern int gaussian_elim4(const float a[4][4], const float b[4], float x[4]);

int main(void)
{
    enum { N = 4 };
    static const float a[N][N] = {
        {0.0f,  2.0f, -4.0f,  1.0f},
        {2.0f,  1.0f,  2.0f, -1.0f},
        {1.0f, -1.0f,  0.0f,  2.0f},
        {3.0f,  0.5f,  2.0f,  1.0f},
    };
    static const float b[N] = {-3.0f, -2.0f, 9.0f, 6.0f};
    /* This solution satisfies the original dense system by direct substitution. */
    static const float expected[N] = {1.0f, -2.0f, 0.5f, 3.0f};
    float output[N] = {0};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int status = gaussian_elim4(a, b, output);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;

    int mismatch = status != 0, nan_or_inf = 0;
    float max_error = 0;
    for (int i = 0; i < N; ++i)
        mismatch += gemmini_check_f32(output[i], expected[i], 1e-5f, &max_error, &nan_or_inf);

    return gemmini_emit_report("cw38_gaussian_elim", "rocket_scalar", "4x4 FP32 linear system, partial pivoting",
                               "system", 1, cycles, instret, cycles, instret, mismatch, nan_or_inf,
                               gemmini_abs_f32_to_u32_e6(max_error),
                               "direct gaussian_elim4 call; checked solution and solver status (1e-5)");
}
