#include "coral_host.h"
#include "coral_vec.h"

static void gemv_ref(const float *A, const float *x, float *y, int m, int k) {
  int i, j;
  for (i = 0; i < m; i++) {
    float sum = 0.f;
    for (j = 0; j < k; j++)
      sum += A[i * k + j] * x[j];
    y[i] = sum;
  }
}

static void gemv_vec(const float *A, const float *x, float *y, int m, int k) {
  int i;
  for (i = 0; i < m; i++)
    y[i] = vec_dot_f32(A + i * k, x, k);
}

int main(void) {
  enum { M = 16, K = 16 };
  float a[M * K], x[K], y[M], ref[M];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < M * K; i++)
    a[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < K; i++)
    x[i] = (float)(i % 7 - 3) * 0.125f;
  gemv_ref(a, x, ref, M, K);
  t0 = rd_cycles();
  gemv_vec(a, x, y, M, K);
  t1 = rd_cycles();
  fail = check_f("ah15_gemv", y, ref, M);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah15_gemv\n" : "PASS ah15_gemv\n");
  return fail;
}
