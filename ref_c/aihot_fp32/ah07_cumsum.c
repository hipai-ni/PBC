/* cumsum_fp32 — 含自身的前缀和。 */
#include <stdio.h>

void cumsum_fp32(const float* x, float* y, int n) {
  int i;
  float acc = 0.f;
  /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法；更新后的 acc -> y[i]。
   * 写 y 不覆盖后续输入；依赖通过 acc 传递，不回读 y[i-1]。
   */
  for (i = 0; i < n; ++i) {
    acc += x[i];
    y[i] = acc;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  float x[n], y[n];
  for (int i = 0; i < n; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  cumsum_fp32(x, y, n);
  printf("cumsum_fp32: n=%d, y[last]=%.9g\n", n, y[n - 1]);
  return 0;
}
#endif
