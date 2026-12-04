/* bp — dX = dY @ W^T，dW = X^T @ dY。算法同 benchmark aihot/cpu/bp.c。 */
#include <stdio.h>

static void gemm_nt(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
    float* C, int ldc) {
  int i, j, k;
  /* i/j 迭代间无依赖（A/B 与 C 不重叠）：各 (i,j) 单独求 sum，写 C[i,j]。 */
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0.f;
      /* 迭代间有依赖：第 k 次的 sum -> 第 k+1 次加法。 */
      for (k = 0; k < K; ++k) {
        sum += A[(size_t)i * lda + k] * B[(size_t)j * ldb + k];
      }
      /* 点积循环完成 -> 写 C[i,j]。 */
      C[(size_t)i * ldc + j] = sum;
    }
  }
}

static void gemm_tn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
    float* C, int ldc) {
  int i, j, k;
  /* i/j 迭代间无依赖（A/B 与 C 不重叠）：各 (i,j) 单独求 sum，写 C[i,j]。 */
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0.f;
      /* 迭代间有依赖：第 k 次的 sum -> 第 k+1 次加法。 */
      for (k = 0; k < K; ++k) {
        sum += A[(size_t)k * lda + i] * B[(size_t)k * ldb + j];
      }
      /* 点积循环完成 -> 写 C[i,j]。 */
      C[(size_t)i * ldc + j] = sum;
    }
  }
}

void bp_fp32(const float* X, const float* W, const float* dY, float* dX, float* dW,
    int M, int K, int N) {
  /* 两次 GEMM 无结果依赖（输入输出不重叠）：分别写 dX/dW，共享只读 dY。 */
  gemm_nt(M, K, N, dY, N, W, N, dX, K);
  gemm_tn(K, N, M, X, K, dY, N, dW, N);
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用。 */
/* 修订 2026-11-03：按用户要求，默认规模改为M=K=N=16。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int m = 8, k = 16, n = 8;
  float x[m * k], w[k * n], dy[m * n], dx[m * k], dw[k * n];
  for (int i = 0; i < m * k; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < k * n; ++i) {
    w[i] = (float)(i % 7 - 3) * 0.125f;
  }
  for (int i = 0; i < m * n; ++i) {
    dy[i] = (float)(i % 11 - 5) * 0.125f;
  }
  bp_fp32(x, w, dy, dx, dw, m, k, n);
  printf("bp_fp32: m=%d, k=%d, n=%d, dx[0]=%.9g\n", m, k, n, dx[0]);
  return 0;
}
#endif
