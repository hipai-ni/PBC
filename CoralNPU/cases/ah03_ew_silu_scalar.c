#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static void silu(const float *x, float *y, int n) {
  int i;
  for (i = 0; i < n; i++) {
    float e = expf(-fabsf(x[i]));
    y[i] = x[i] >= 0.f ? x[i] / (1.f + e) : (x[i] * e) / (1.f + e);
  }
}

int main(void) {
  enum { N = 64 };
  float x[N], y[N], ref[N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < N; i++)
    x[i] = (float)(i - N / 2) * 0.125f;
  silu(x, ref, N);
  t0 = rd_cycles();
  silu(x, y, N);
  t1 = rd_cycles();
  fail = check_f("ah03_ew_silu", y, ref, N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah03_ew_silu\n" : "PASS ah03_ew_silu\n");
  return fail;
}
