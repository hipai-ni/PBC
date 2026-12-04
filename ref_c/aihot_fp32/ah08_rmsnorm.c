/* rmsnorm_fp32 — y = x * rsqrt(mean(x^2)+eps) * gamma。按行，无减均值。 */
#include <math.h>
#include <stdio.h>

void rmsnorm_fp32(const float* x, const float* gamma, float* y, int rows, int cols, float eps) {
  int r, c;
  /* r 迭代间无依赖（y 不覆盖后续输入）：各行分别计算 ms、inv 和输出。 */
  for (r = 0; r < rows; ++r) {
    const float* row = x + (size_t)r * (size_t)cols;
    float* orow = y + (size_t)r * (size_t)cols;
    float ms = 0.f, inv;
    /* 迭代间有依赖：第 c 次的 ms 结果 -> 第 c+1 次加法。 */
    for (c = 0; c < cols; ++c) {
      ms += row[c] * row[c];
    }
    /* 平方和循环完成 -> 计算 inv -> 开始输出循环。 */
    ms /= (float)cols;
    inv = 1.f / sqrtf(ms + eps);
    /* 迭代间无依赖：各次只读共享的 inv，写各自的 orow[c]。 */
    for (c = 0; c < cols; ++c) {
      orow[c] = row[c] * inv * gamma[c];
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 16, cols = 16;
  const float eps = 1e-6f;
  float x[rows * cols], gamma[cols], y[rows * cols];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < cols; ++i) {
    gamma[i] = 1.f + (float)(i % 5) * 0.125f;
  }
  rmsnorm_fp32(x, gamma, y, rows, cols, eps);
  printf("rmsnorm_fp32: rows=%d, cols=%d, y[0]=%.9g\n", rows, cols, y[0]);
  return 0;
}
#endif
