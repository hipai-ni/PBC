/* convolution — NCHW 3x3 valid，im2col + GEMM。
 * 算法同 benchmark aihot/cpu/convolution.c。
 * im2col 形状为 [K, oh*ow]，GEMM 的 B 行距为 oh*ow。
 * 修订 2026-11-02：修正 B 行距；独立检查覆盖非方形输入和非均匀权重。
 */
#include <stdio.h>

static void gemm_nn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
    float* C, int ldc) {
  int i, j, k;
  /* i/j 迭代间无依赖（A/B 与 C 不重叠）：各 (i,j) 单独求 sum，写 C[i,j]。 */
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0.f;
      /* 迭代间有依赖：第 k 次的 sum -> 第 k+1 次加法。 */
      for (k = 0; k < K; ++k) {
        sum += A[(size_t)i * lda + k] * B[(size_t)k * ldb + j];
      }
      /* 点积循环完成 -> 写 C[i,j]。 */
      C[(size_t)i * ldc + j] = sum;
    }
  }
}

static void im2col_nchw(const float* im, float* col, int c, int h, int w, int oh, int ow, int kh, int kw) {
  int c_im, h_col, w_col, i, j;
  /* c_im/h_col/w_col 迭代间无依赖（im/col 不重叠）：各窗口写不同的 col 元素。 */
  for (c_im = 0; c_im < c; ++c_im) {
    for (h_col = 0; h_col < oh; ++h_col) {
      for (w_col = 0; w_col < ow; ++w_col) {
        const int c_col = c_im * kh * kw;
        float* col_ptr = col + ((c_col * oh + h_col) * ow + w_col);
        const float* im_ptr = im + c_im * h * w + h_col * w + w_col;
        /* i/j 迭代间仅有地址依赖：本次 col_ptr + oh*ow -> 下次写入地址。 */
        for (i = 0; i < kh; ++i) {
          for (j = 0; j < kw; ++j) {
            *col_ptr = im_ptr[i * w + j];
            col_ptr += oh * ow;
          }
        }
      }
    }
  }
}

void convolution_fp32(const float* in, const float* weight, float* out, float* col, int n,
    int c, int h, int w, int oc, int kh, int kw) {
  const int oh = h - kh + 1, ow = w - kw + 1, k = c * kh * kw;
  int ni;
  /* ni 间有工作区复用顺序：前次 GEMM 读完 col -> 下次 im2col 覆盖 col。
   * 输入、输出和 col 互不重叠时，各 batch 的输出结果互不依赖。
   */
  for (ni = 0; ni < n; ++ni) {
    const size_t off_im = (size_t)ni * c * h * w;
    const size_t off_out = (size_t)ni * oc * oh * ow;
    /* 本 batch：im2col 写 col -> GEMM 读 col -> 写 out。 */
    im2col_nchw(in + off_im, col, c, h, w, oh, ow, kh, kw);
    gemm_nn(oc, oh * ow, k, weight, k, col, oh * ow, out + off_out, oh * ow);
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int batch = 1, channels = 2, out_channels = 2;
  const int h = 6, w = 6, kh = 3, kw = 3;
  const int oh = h - kh + 1, ow = w - kw + 1, k = channels * kh * kw;
  float x[batch * channels * h * w], weight[out_channels * k];
  float col[k * oh * ow], y[batch * out_channels * oh * ow];
  for (int i = 0; i < batch * channels * h * w; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  for (int i = 0; i < out_channels * k; ++i) {
    weight[i] = (float)(i % 7 - 3) * 0.125f;
  }
  convolution_fp32(x, weight, y, col, batch, channels, h, w, out_channels, kh, kw);
  printf("convolution_fp32: h=%d, w=%d, y[0]=%.9g\n", h, w, y[0]);
  return 0;
}
#endif
