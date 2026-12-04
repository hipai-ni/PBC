/* causal_mask — FP32 原地把 j>i 的分数写成 -inf。下标谓词，无乘加。 */
/* 修订 2026-11-06：仅保留 FP32，函数名去掉精度后缀。 */
#include <math.h>
#include <stdio.h>

void causal_mask(float* s, int n) {
  int i, j;
  /* i/j 迭代间无依赖：各 (i,j) 条件写不同的 s 元素，不读取旧值。 */
  for (i = 0; i < n; ++i) {
    for (j = 0; j < n; ++j) {
      if (j > i) {
        s[(size_t)i * (size_t)n + (size_t)j] = -INFINITY;
      }
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int n = 16;
  float scores[n * n];
  for (int i = 0; i < n * n; ++i) {
    scores[i] = (float)(i % 17 - 8) * 0.125f;
  }
  causal_mask(scores, n);
  printf("causal_mask: n=%d, scores[0]=%.9g\n", n, scores[0]);
  return 0;
}
#endif
