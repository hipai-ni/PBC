#include "coral_host.h"
#include "coral_vec.h"

static void im2col(const float *im, float *col, int c, int h, int w, int oh, int ow, int kh, int kw) {
  int c_im, h_col, w_col, i, j;
  for (c_im = 0; c_im < c; c_im++) {
    for (h_col = 0; h_col < oh; h_col++) {
      for (w_col = 0; w_col < ow; w_col++) {
        int c_col = c_im * kh * kw;
        float *col_ptr = col + ((c_col * oh + h_col) * ow + w_col);
        const float *im_ptr = im + c_im * h * w + h_col * w + w_col;
        for (i = 0; i < kh; i++) {
          for (j = 0; j < kw; j++) {
            *col_ptr = im_ptr[i * w + j];
            col_ptr += oh * ow;
          }
        }
      }
    }
  }
}

static void conv_ref_gemm(int M, int N, int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++) {
      float sum = 0.f;
      for (k = 0; k < K; k++)
        sum += A[i * lda + k] * B[k * ldb + j];
      C[i * ldc + j] = sum;
    }
  }
}

int main(void) {
  enum { C = 2, OC = 2, H = 6, W = 6, KH = 3, KW = 3 };
  enum { OH = H - KH + 1, OW = W - KW + 1, K = C * KH * KW, N = OH * OW };
  float x[C * H * W], weight[OC * K], col[K * N], y[OC * N], ref[OC * N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < C * H * W; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < OC * K; i++)
    weight[i] = (float)(i % 7 - 3) * 0.125f;
  im2col(x, col, C, H, W, OH, OW, KH, KW);
  conv_ref_gemm(OC, N, K, weight, K, col, N, ref, N);
  t0 = rd_cycles();
  gemm_nn_f32(OC, N, K, weight, K, col, N, y, N);
  t1 = rd_cycles();
  fail = check_f("ah23_convolution", y, ref, OC * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah23_convolution\n" : "PASS ah23_convolution\n");
  return fail;
}
