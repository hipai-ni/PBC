/* safety_softmax_fp32 — 按行三遍：max、exp、除以和。算法同 benchmark aihot/cpu/safety_softmax_fp32.c。 */
#include <float.h>
#include <math.h>
#include <stdio.h>

void safety_softmax_fp32(const float* in, float* out, int rows, int cols) {
  int r, c;
  /* r 迭代间无依赖（out 不覆盖后续输入）：各行分别计算 tmax/tsum 和输出。 */
  for (r = 0; r < rows; ++r) {
    const float* row = in + (size_t)r * (size_t)cols;
    float* orow = out + (size_t)r * (size_t)cols;
    float tmax = -FLT_MAX, tsum = 0.f;
    /* 迭代间有依赖：第 c 次的 tmax -> 第 c+1 次最大值比较。 */
    for (c = 0; c < cols; ++c) {
      tmax = fmaxf(tmax, row[c]);
    }
    /* 最大值循环完成 -> exp/求和循环；第 c 次的 tsum -> 第 c+1 次加法。 */
    for (c = 0; c < cols; ++c) {
      orow[c] = expf(row[c] - tmax);
      tsum += orow[c];
    }
    /* 求和循环完成 -> 归一化；迭代间无依赖：只读最终 tsum，分别改写 orow[c]。 */
    for (c = 0; c < cols; ++c) {
      orow[c] /= tsum;
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 4, cols = 16;
  float x[rows * cols], y[rows * cols];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  safety_softmax_fp32(x, y, rows, cols);
  printf("safety_softmax_fp32: rows=%d, cols=%d, y[0]=%.9g\n", rows, cols, y[0]);
  return 0;
}
#endif
