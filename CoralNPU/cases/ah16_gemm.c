#include "coral_host.h"
#include "coral_vec.h"

static void gemm_ref(int M, int N, int K, const float *A, const float *B, float *C) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++) {
      float sum = 0.f;
      for (k = 0; k < K; k++)
        sum += A[i * K + k] * B[k * N + j];
      C[i * N + j] = sum;
    }
  }
}

int main(void) {
  enum { M = 8, N = 8, K = 16 };
  float a[M * K], b[K * N], y[M * N], ref[M * N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < M * K; i++)
    a[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < K * N; i++)
    b[i] = (float)(i % 7 - 3) * 0.125f;
  gemm_ref(M, N, K, a, b, ref);
  t0 = rd_cycles();
  gemm_nn_f32(M, N, K, a, K, b, N, y, N);
  t1 = rd_cycles();
  fail = check_f("ah16_gemm", y, ref, M * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah16_gemm\n" : "PASS ah16_gemm\n");
  return fail;
}
