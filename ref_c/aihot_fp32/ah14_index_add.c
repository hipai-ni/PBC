/* index_add_fp32 — out[idx[i]] += val[i]。间接读改写，同一行多次命中要累加。 */
#include <stdio.h>

void index_add_fp32(float* out, const int* idx, const float* val, int n, int d) {
  int i, j;
  /* i 迭代间可能有依赖：idx 重复时，前次写回的 out[idx[i],j] -> 后次同地址加法。
   * idx/val 与 out 不重叠；out 的初值由调用方提供，本函数不清零。
   */
  for (i = 0; i < n; ++i) {
    /* j 迭代间无依赖：本行各列更新不同的 out 元素。 */
    for (j = 0; j < d; ++j) {
      out[(size_t)idx[i] * (size_t)d + (size_t)j] += val[(size_t)i * (size_t)d + (size_t)j];
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 16, dim = 16, out_rows = 16;
  float values[rows * dim], y[out_rows * dim];
  int idx[rows];
  for (int i = 0; i < rows * dim; ++i) {
    values[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < out_rows * dim; ++i) {
    y[i] = 0.f;
  }
  for (int i = 0; i < rows; ++i) {
    idx[i] = i % 7;
  }
  index_add_fp32(y, idx, values, rows, dim);
  printf("index_add_fp32: rows=%d, dim=%d, y[0]=%.9g\n", rows, dim, y[0]);
  return 0;
}
#endif
