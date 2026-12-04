/* transpose — [M,K] -> [K,M]。算法同 benchmark aihot/cpu/transpose.c。 */
#include <stdio.h>

void transpose_fp32(const float* in, float* out, int M, int K) {
  int m, k;
  /* m/k 迭代间无依赖（in/out 不重叠）：各 (m,k) 写不同的 out[k,m]。 */
  for (m = 0; m < M; ++m) {
    for (k = 0; k < K; ++k) {
      out[(size_t)k * (size_t)M + (size_t)m] = in[(size_t)m * (size_t)K + (size_t)k];
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 32, cols = 32;
  float x[rows * cols], y[rows * cols];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)i * 0.125f;
  }
  transpose_fp32(x, y, rows, cols);
  printf("transpose_fp32: rows=%d, cols=%d, y[1]=%.9g\n", rows, cols, y[1]);
  return 0;
}
#endif
