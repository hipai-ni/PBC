/* gather — out[i, j] = table[idx[i], j]。嵌入查找，间接读。 */
#include <stdio.h>

void gather_fp32(const float* table, const int* idx, float* out, int n, int d) {
  int i, j;
  /* i/j 迭代间无依赖（输入与 out 不重叠）：各 (i,j) 写不同的 out 元素，重复 idx 只读同一表行。 */
  for (i = 0; i < n; ++i) {
    for (j = 0; j < d; ++j) {
      out[(size_t)i * (size_t)d + (size_t)j] = table[(size_t)idx[i] * (size_t)d + (size_t)j];
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 32, dim = 32, table_rows = 64;
  float table[table_rows * dim], y[rows * dim];
  int idx[rows];
  for (int i = 0; i < table_rows * dim; ++i) {
    table[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < rows; ++i) {
    idx[i] = (i * 7) % table_rows;
  }
  gather_fp32(table, idx, y, rows, dim);
  printf("gather_fp32: rows=%d, dim=%d, y[0]=%.9g\n", rows, dim, y[0]);
  return 0;
}
#endif
