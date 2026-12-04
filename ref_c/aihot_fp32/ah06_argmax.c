/* argmax — 按行第一个最大值的下标。相等时保留先出现的下标。 */
#include <stdio.h>

void argmax_fp32(const float* in, int* idx, int rows, int cols) {
  int r, c;
  /* r 迭代间无依赖（in/idx 不重叠）：各行单独求 mv/best，写 idx[r]。 */
  for (r = 0; r < rows; ++r) {
    int best = 0;
    float mv = in[(size_t)r * (size_t)cols];
    /* 迭代间有依赖：第 c 次的 mv/best -> 第 c+1 次比较和更新。 */
    for (c = 1; c < cols; ++c) {
      float v = in[(size_t)r * (size_t)cols + (size_t)c];
      if (v > mv) {
        mv = v;
        best = c;
      }
    }
    /* 最大值扫描完成 -> 写 idx[r]；相等时保留先出现的下标。 */
    idx[r] = best;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 8, cols = 8;
  float x[rows * cols];
  int idx[rows];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  argmax_fp32(x, idx, rows, cols);
  printf("argmax_fp32: rows=%d, cols=%d, idx[0]=%d\n", rows, cols, idx[0]);
  return 0;
}
#endif
