/* swiglu_fp32 — y = silu(a) * b。两路逐点融合，不是 silu(a*b)。 */
#include <math.h>
#include <stdio.h>

void swiglu_fp32(const float* a, const float* b, float* y, int n) {
  int i;
  /* 迭代间无依赖（y 不覆盖后续输入）：各 i 分别计算 e、s 和 y[i]。 */
  for (i = 0; i < n; ++i) {
    const float e = expf(-fabsf(a[i]));
    const float s = a[i] >= 0.f ? a[i] / (1.f + e) : (a[i] * e) / (1.f + e);
    y[i] = s * b[i];
  }
}

/* 修订 2026-11-02：统一FP32入口，SiLU指数使用非正输入；main只准备数据并调用。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  float a[n], b[n], y[n];
  for (int i = 0; i < n; ++i) {
    a[i] = (float)(i % 17 - 8) * 0.25f;
    b[i] = (float)(i % 11 - 5) * 0.125f;
  }
  swiglu_fp32(a, b, y, n);
  printf("swiglu_fp32: n=%d, y[0]=%.9g\n", n, y[0]);
  return 0;
}
#endif
