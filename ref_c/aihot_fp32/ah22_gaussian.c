/* gaussian — Box-Muller，每个输出一对均匀数。算法同 benchmark aihot/cpu/gaussian.c。 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static uint32_t lcg(uint32_t* s) {
  *s = (*s * 1664525u + 1013904223u);
  return *s;
}
static float uniform01(uint32_t* s) {
  return (lcg(s) & 0x00FFFFFFu) / 16777216.f;
}

void gaussian_fp32(float* out, int n, uint32_t seed, float min_uniform) {
  int i;
  /* 迭代间无依赖：每个 i 单独初始化 st，写各自的 out[i]。 */
  for (i = 0; i < n; ++i) {
    uint32_t st = seed + (uint32_t)i * 747796405u + 2891336453u;
    float u1 = uniform01(&st);
    /* 同一次迭代内：第一次 uniform01 更新的 st -> 第二次 uniform01。 */
    float u2 = uniform01(&st);
    u1 = fmaxf(u1, min_uniform);
    out[i] = sqrtf(-2.f * logf(u1)) * cosf(2.f * 3.14159265f * u2);
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  const uint32_t seed = 12345u;
  const float min_uniform = 1e-7f;
  float y[n];
  gaussian_fp32(y, n, seed, min_uniform);
  printf("gaussian_fp32: n=%d, y[0]=%.9g\n", n, y[0]);
  return 0;
}
#endif
