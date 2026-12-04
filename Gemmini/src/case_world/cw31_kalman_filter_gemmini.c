#include "gemmini_bench.h"

extern void kalman_filter(const float *z, int n, float q, float r, float *x_est, float *p_est);

int main(void)
{
    enum { N = 8 };
    static const float observations[N] = {4.0f, 4.6f, 4.9f, 5.1f, 4.8f, 5.2f, 5.05f, 4.95f};
    const float process_noise = 0.05f, observation_noise = 0.25f;
    float estimate[N] = {0}, variance[N] = {0};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    kalman_filter(observations, N, process_noise, observation_noise, estimate, variance);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;

    int mismatch = 0, nan_or_inf = 0;
    float max_error = 0;
    double x = observations[0], p = 1.0;
    for (int i = 0; i < N; ++i) {
        /* Variance-weighted mean and harmonic variance in FP64. */
        double prediction = p + process_noise;
        double weight = prediction + observation_noise;
        x = (observation_noise * x + prediction * observations[i]) / weight;
        p = prediction * observation_noise / weight;
        mismatch += gemmini_check_f32(estimate[i], (float)x, 1e-5f, &max_error, &nan_or_inf);
        mismatch += gemmini_check_f32(variance[i], (float)p, 1e-5f, &max_error, &nan_or_inf);
    }

    return gemmini_emit_report("cw31_kalman_filter", "rocket_scalar", "8 FP32 observations, q=0.05 r=0.25",
                               "sample", N, cycles, instret, cycles, instret, mismatch, nan_or_inf,
                               gemmini_abs_f32_to_u32_e6(max_error),
                               "direct kalman_filter call; FP64 state and variance oracle (1e-5)");
}
