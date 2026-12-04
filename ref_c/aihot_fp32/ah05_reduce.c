/* reduce — 按行求和 [rows, cols] -> [rows]。算法同 benchmark aihot/cpu/reduce.c。 */
#include <stdio.h>

void reduce_fp32(const float* in, float* out, int rows, int cols) {
  int r, c;
  /* r 迭代间无依赖（out 不覆盖后续输入）：各行单独求 sum，写 out[r]。 */
  for (r = 0; r < rows; ++r) {
    float sum = 0.f;
    /* 迭代间有依赖：第 c 次的 sum -> 第 c+1 次加法。 */
    for (c = 0; c < cols; ++c) {
      sum += in[(size_t)r * (size_t)cols + (size_t)c];
    }
    /* 求和循环完成 -> 写 out[r]。 */
    out[r] = sum;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 32, cols = 32;
  float x[rows * cols], y[rows];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  reduce_fp32(x, y, rows, cols);
  printf("reduce_fp32: rows=%d, cols=%d, y[0]=%.9g\n", rows, cols, y[0]);
  return 0;
}
#endif
