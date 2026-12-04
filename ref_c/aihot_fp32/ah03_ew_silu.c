/* ew_silu_fp32 — y = x * sigmoid(x) = x / (1 + exp(-x))。逐点超越函数。 */
#include <math.h>
#include <stdio.h>

void ew_silu_fp32(const float* x, float* y, int n) {
  int i;
  /* 迭代间无依赖（y 不覆盖后续输入）：各 i 分别计算 e 和 y[i]。 */
  for (i = 0; i < n; ++i) {
    const float e = expf(-fabsf(x[i]));
    y[i] = x[i] >= 0.f ? x[i] / (1.f + e) : (x[i] * e) / (1.f + e);
  }
}

/* 修订 2026-11-02：统一FP32入口，SiLU指数使用非正输入；main只准备数据并调用。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  float x[n], y[n];
  for (int i = 0; i < n; ++i) {
    x[i] = (float)(i - n / 2) * 0.125f;
  }
  ew_silu_fp32(x, y, n);
  printf("ew_silu_fp32: n=%d, y[0]=%.9g\n", n, y[0]);
  return 0;
}
#endif
