/* rope_fp32 — 相邻维成对旋转。cos/sin 由调用方按位置给好，形状 [n, d/2]。 */
#include <math.h>
#include <stdio.h>

void rope_fp32(const float* x, const float* cosv, const float* sinv, float* y, int n, int d) {
  int t, p, pairs = d / 2;
  /* t/p 迭代间无依赖（y 不覆盖后续输入）：各 (t,p) 写各自的一对 y 元素。 */
  for (t = 0; t < n; ++t) {
    for (p = 0; p < pairs; ++p) {
      float x0 = x[(size_t)t * (size_t)d + (size_t)(2 * p)];
      float x1 = x[(size_t)t * (size_t)d + (size_t)(2 * p + 1)];
      float c = cosv[(size_t)t * (size_t)pairs + (size_t)p];
      float s = sinv[(size_t)t * (size_t)pairs + (size_t)p];
      /* 两个输出均使用原始 x0/x1，不使用彼此的结果。 */
      y[(size_t)t * (size_t)d + (size_t)(2 * p)] = x0 * c - x1 * s;
      y[(size_t)t * (size_t)d + (size_t)(2 * p + 1)] = x0 * s + x1 * c;
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int tokens = 32, dim = 32, pairs = dim / 2;
  float x[tokens * dim], cosv[tokens * pairs], sinv[tokens * pairs], y[tokens * dim];
  for (int i = 0; i < tokens * dim; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int t = 0; t < tokens; ++t) {
    for (int p = 0; p < pairs; ++p) {
      const float angle = (float)t * 0.01f + (float)p * 0.03125f;
      cosv[t * pairs + p] = cosf(angle);
      sinv[t * pairs + p] = sinf(angle);
    }
  }
  rope_fp32(x, cosv, sinv, y, tokens, dim);
  printf("rope_fp32: tokens=%d, dim=%d, y[0]=%.9g\n", tokens, dim, y[0]);
  return 0;
}
#endif
