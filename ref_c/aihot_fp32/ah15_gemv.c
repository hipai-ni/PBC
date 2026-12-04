/* gemv_fp32 — y = A[m,k] * x[k]。矩阵只复用一次，算术强度低于 gemm。 */
#include <stdio.h>

void gemv_fp32(const float* A, const float* x, float* y, int m, int k) {
  int i, j;
  /* i 迭代间无依赖（y 不覆盖后续输入）：各行单独求 sum，写 y[i]。 */
  for (i = 0; i < m; ++i) {
    float sum = 0.f;
    /* 迭代间有依赖：第 j 次的 sum -> 第 j+1 次加法。 */
    for (j = 0; j < k; ++j) {
      sum += A[(size_t)i * (size_t)k + (size_t)j] * x[j];
    }
    /* 点积循环完成 -> 写 y[i]。 */
    y[i] = sum;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 16, cols = 16;
  float a[rows * cols], x[cols], y[rows];
  for (int i = 0; i < rows * cols; ++i) {
    a[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < cols; ++i) {
    x[i] = (float)(i % 7 - 3) * 0.125f;
  }
  gemv_fp32(a, x, y, rows, cols);
  printf("gemv_fp32: rows=%d, cols=%d, y[0]=%.9g\n", rows, cols, y[0]);
  return 0;
}
#endif
