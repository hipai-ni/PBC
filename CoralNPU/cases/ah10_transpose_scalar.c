#include "coral_host.h"
#include "coral_vec.h"

static void transpose(const float *in, float *out, int M, int K) {
  int m, k;
  for (m = 0; m < M; m++)
    for (k = 0; k < K; k++)
      out[k * M + m] = in[m * K + k];
}

int main(void) {
  enum { R = 32, C = 32 };
  float x[R * C], y[R * C], ref[R * C];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)i * 0.125f;
  transpose(x, ref, R, C);
  t0 = rd_cycles();
  transpose(x, y, R, C);
  t1 = rd_cycles();
  fail = check_f("ah10_transpose", y, ref, R * C);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah10_transpose\n" : "PASS ah10_transpose\n");
  return fail;
}
