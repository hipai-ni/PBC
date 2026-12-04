/* scaling — y[i] = x[i] * scale。算法同 benchmark aihot/cpu/scaling.c。 */
#include <stdio.h>

void scaling_fp32(const float* in, float* out, int n, float scale) {
  int i;
  /* 迭代间无依赖（out 不覆盖后续输入）：只读共享的 scale，写各自的 out[i]。 */
  for (i = 0; i < n; ++i) {
    out[i] = in[i] * scale;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 64;
  const float scale = 0.5f;
  float x[n], y[n];
  for (int i = 0; i < n; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.25f;
  }
  scaling_fp32(x, y, n, scale);
  printf("scaling_fp32: n=%d, y[0]=%.9g\n", n, y[0]);
  return 0;
}
#endif
