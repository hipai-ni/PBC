#define BN_SELFTEST 1
// Description:
//     Integer inference BatchNorm for BatchNorm.v.
//     Original float contract:
//         y[i] = gamma * (x[i] - mean) / sqrt(var + eps) + beta
//     Host fuses the channel constants (std must divide gamma):
//         scale = gamma / std
//         bias  = beta - mean * scale
//         y[i]  = (int32)((uint32)x[i] * (uint32)scale) + bias
//     The 32-bit product truncation matches hevy grp4 in UPU_DP_PROC_0.
//     n <= 0 writes nothing. Exact in-place use is valid.
// Revision:
//     r0p0: Integer fused affine reference. 2026/09/19
// ToDo:
//     None. C results alone do not establish UPU execution or timing.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef BN_N
#define BN_N 16
#endif

// Default vector matches BatchNorm.v / original case_world numbers
// (mean=10, var=4, eps=0, gamma=6, beta=5 → std=2, scale=3, bias=-25).
#ifndef BN_MEAN
#define BN_MEAN 10
#endif
#ifndef BN_VAR
#define BN_VAR 4
#endif
#ifndef BN_GAMMA
#define BN_GAMMA 6
#endif
#ifndef BN_BETA
#define BN_BETA 5
#endif
#ifndef BN_EPS
#define BN_EPS 0
#endif

// ============ 1. Integer square root (floor) ============
static int32_t bn_isqrt(uint32_t n)
{
    uint32_t op = n;
    uint32_t res = 0;
    uint32_t one = 1u << 30;

    while (one > op)
        one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return (int32_t)res;
}

// ============ 2. Fuse BN constants to affine y = x*scale + bias ============
void BatchNorm_fuse(int32_t mean, int32_t var, int32_t gamma, int32_t beta,
                    int32_t eps, int32_t *scale, int32_t *bias)
{
    int32_t acc = var + eps;
    int32_t std;

    if (acc < 0)
        acc = 0;
    std = bn_isqrt((uint32_t)acc);
    if (std == 0)
        std = 1;
    *scale = gamma / std;
    *bias = beta - mean * (*scale);
}

// ============ 3. Elementwise fused BatchNorm ============
void BatchNorm(const int32_t *x, int32_t *y, int n,
               int32_t mean, int32_t var, int32_t gamma, int32_t beta, int32_t eps)
{
    int32_t scale;
    int32_t bias;
    int i;

    BatchNorm_fuse(mean, var, gamma, beta, eps, &scale, &bias);
    for (i = 0; i < n; ++i) {
        uint32_t prod = (uint32_t)x[i] * (uint32_t)scale;
        y[i] = (int32_t)prod + bias;
    }
}

#include "perf_monitor.h"

#ifdef BN_SELFTEST
static int32_t ref_unfused(int32_t x, int32_t mean, int32_t var,
                           int32_t gamma, int32_t beta, int32_t eps)
{
    int32_t acc = var + eps;
    int32_t std = bn_isqrt((uint32_t)(acc < 0 ? 0 : acc));
    if (std == 0)
        std = 1;
    return gamma * (x - mean) / std + beta;
}

int main(void)
{
    int32_t x[BN_N], y[BN_N];
    int32_t scale, bias;
    int i;
    int fail = 0;
    uint64_t t0, t1;

    BatchNorm_fuse(BN_MEAN, BN_VAR, BN_GAMMA, BN_BETA, BN_EPS, &scale, &bias);
    for (i = 0; i < BN_N; ++i)
        x[i] = (int32_t)(0x01230000 + i);

    t0 = perf_monitor_start();
    BatchNorm(x, y, BN_N, BN_MEAN, BN_VAR, BN_GAMMA, BN_BETA, BN_EPS);
    t1 = perf_monitor_end();
    printf("LAT BatchNorm cycles=%u\n", (unsigned)(t1 - t0));

    printf("[BatchNorm] n=%d mean=%d var=%d gamma=%d beta=%d eps=%d\n",
           BN_N, BN_MEAN, BN_VAR, BN_GAMMA, BN_BETA, BN_EPS);
    printf("[BatchNorm] scale=%d bias=%d\n", scale, bias);

    for (i = 0; i < BN_N; ++i) {
        int32_t u = ref_unfused(x[i], BN_MEAN, BN_VAR, BN_GAMMA, BN_BETA, BN_EPS);
        int32_t f = (int32_t)((uint32_t)x[i] * (uint32_t)scale) + bias;
        if (y[i] != f || f != u) {
            printf("FAIL i=%d x=0x%08x y=0x%08x fused=0x%08x unfused=0x%08x\n",
                   i, (unsigned)x[i], (unsigned)y[i], (unsigned)f, (unsigned)u);
            fail = 1;
        }
    }
    if (!fail) {
        printf("y[0]=0x%08x y[%d]=0x%08x\n",
               (unsigned)y[0], BN_N - 1, (unsigned)y[BN_N - 1]);
        printf("RESULT: PASS\n");
    } else {
        printf("RESULT: FAIL\n");
    }
    return fail;
}
#endif
