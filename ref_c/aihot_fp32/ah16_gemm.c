/* gemm — C[m,n] = A[m,k] * B[k,n]，行主序。A/B/C 的 leading 分别是 k/n/n。 */
#include <stdio.h>

void gemm_fp32(int M, int N, int K, const float* A, const float* B, float* C) {
  int i, j, k;
  /* i/j 迭代间无依赖（A/B 与 C 不重叠）：各 (i,j) 单独求 sum，写 C[i,j]。 */
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0.f;
      /* 迭代间有依赖：第 k 次的 sum -> 第 k+1 次加法。 */
      for (k = 0; k < K; ++k) {
        sum += A[(size_t)i * (size_t)K + (size_t)k] * B[(size_t)k * (size_t)N + (size_t)j];
      }
      /* 点积循环完成 -> 写 C[i,j]。 */
      C[(size_t)i * (size_t)N + (size_t)j] = sum;
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-03：按用户要求，默认规模改为16x16x16；参数化算子接口保持。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int m = 8, n = 8, k = 16;
  float a[m * k], b[k * n], y[m * n];
  for (int i = 0; i < m * k; ++i) {
    a[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < k * n; ++i) {
    b[i] = (float)(i % 7 - 3) * 0.125f;
  }
  gemm_fp32(m, n, k, a, b, y);
  printf("gemm_fp32: m=%d, n=%d, k=%d, y[0]=%.9g\n", m, n, k, y[0]);
  return 0;
}
#endif
