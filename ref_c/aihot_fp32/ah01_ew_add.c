/* ew_add_fp32 — y[i] = a[i] + b[i]。逐点加法，无归约。 */
#include <stdio.h>

void ew_add_fp32(const float* a, const float* b, float* y, int n) {
  int i;
  /* 迭代间无依赖（y 不覆盖后续输入）：各 i 写各自的 y[i]。 */
  for (i = 0; i < n; ++i) {
    y[i] = a[i] + b[i];
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  float a[n], b[n], y[n];
  for (int i = 0; i < n; ++i) {
    a[i] = (float)(i % 17 - 8) * 0.25f;
    b[i] = (float)(i % 11 - 5) * 0.125f;
  }
  ew_add_fp32(a, b, y, n);
  printf("ew_add_fp32: n=%d, y[0]=%.9g\n", n, y[0]);
  return 0;
}
#endif
