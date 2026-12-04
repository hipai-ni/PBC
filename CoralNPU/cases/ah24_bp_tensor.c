#include "coral_host.h"
#include "coral_vec.h"
#include "coral_vme.h"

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
  /* dx[i,j] = sum_k dy[i,k] * w[j,k]; dw[i,j] = sum_k x[k,i] * dy[k,j]. */
  vme_outer(M, K, N, dy, N, 1, w, 1, N, dx, K);
  vme_outer(K, N, M, x, 1, K, dy, N, 1, dw, N);
  t1 = rd_cycles();
  fail = check_f("ah24_bp dx", dx, rx, M * K);
  if (!fail)
    fail = check_f("ah24_bp dw", dw, rw, K * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah24_bp\n" : "PASS ah24_bp\n");
  return fail;
}
