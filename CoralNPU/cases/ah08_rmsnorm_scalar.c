#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static void rms(const float *x, const float *gamma, float *y, int rows, int cols, float eps) {
  int r, c;
  for (r = 0; r < rows; r++) {
    const float *row = x + r * cols;
    float ms = 0.f, inv;
    for (c = 0; c < cols; c++)
      ms += row[c] * row[c];
    ms /= (float)cols;
    inv = 1.f / sqrtf(ms + eps);
    for (c = 0; c < cols; c++)
      y[r * cols + c] = row[c] * inv * gamma[c];
  }
}

int main(void) {
  enum { R = 16, C = 16 };
  float x[R * C], gamma[C], y[R * C], ref[R * C];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < C; i++)
    gamma[i] = 1.f + (float)(i % 5) * 0.125f;
  rms(x, gamma, ref, R, C, 1e-6f);
  t0 = rd_cycles();
  rms(x, gamma, y, R, C, 1e-6f);
  t1 = rd_cycles();
  fail = check_f("ah08_rmsnorm", y, ref, R * C);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah08_rmsnorm\n" : "PASS ah08_rmsnorm\n");
  return fail;
}
