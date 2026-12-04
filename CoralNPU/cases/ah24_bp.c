#include "coral_host.h"
#include "coral_vec.h"

static void gemm_tn_vec(int M, int N, int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    j = 0;
    while (j < N) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(N - j));
      vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.f, vl);
      for (k = 0; k < K; k++) {
        vfloat32m4_t b = __riscv_vle32_v_f32m4(B + k * ldb + j, vl);
        acc = __riscv_vfmacc_vf_f32m4(acc, A[k * lda + i], b, vl);
      }
      __riscv_vse32_v_f32m4(C + i * ldc + j, acc, vl);
      j += (int)vl;
    }
  }
}

static void bp_ref(const float *X, const float *W, const float *dY, float *dX, float *dW, int M, int K, int N) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    for (j = 0; j < K; j++) {
      float sum = 0.f;
      for (k = 0; k < N; k++)
        sum += dY[i * N + k] * W[j * N + k];
      dX[i * K + j] = sum;
    }
  }
  for (i = 0; i < K; i++) {
    for (j = 0; j < N; j++) {
      float sum = 0.f;
      for (k = 0; k < M; k++)
        sum += X[k * K + i] * dY[k * N + j];
      dW[i * N + j] = sum;
    }
  }
}

int main(void) {
  enum { M = 8, K = 16, N = 8 };
  float x[M * K], w[K * N], dy[M * N], dx[M * K], dw[K * N], rx[M * K], rw[K * N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < M * K; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < K * N; i++)
    w[i] = (float)(i % 7 - 3) * 0.125f;
  for (i = 0; i < M * N; i++)
    dy[i] = (float)(i % 11 - 5) * 0.125f;
  bp_ref(x, w, dy, rx, rw, M, K, N);
  t0 = rd_cycles();
  gemm_nt_f32(M, K, N, dy, N, w, N, dx, K);
  gemm_tn_vec(K, N, M, x, K, dy, N, dw, N);
  t1 = rd_cycles();
  fail = check_f("ah24_bp dx", dx, rx, M * K);
  if (!fail)
    fail = check_f("ah24_bp dw", dw, rw, K * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah24_bp\n" : "PASS ah24_bp\n");
  return fail;
}
