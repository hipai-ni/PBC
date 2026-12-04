#include "coral_host.h"
#include "coral_vec.h"

static float cos_t(float x) {
  float x2 = x * x;
  return 1.f - x2 * (0.5f - x2 * (1.f / 24.f - x2 / 720.f));
}

static float sin_t(float x) {
  float x2 = x * x;
  return x * (1.f - x2 * (1.f / 6.f - x2 * (1.f / 120.f - x2 / 5040.f)));
}

static void rope(const float *x, const float *c, const float *s, float *y, int n, int d) {
  int t, p, pairs = d / 2;
  for (t = 0; t < n; t++) {
    for (p = 0; p < pairs; p++) {
      float x0 = x[t * d + 2 * p];
      float x1 = x[t * d + 2 * p + 1];
      float cc = c[t * pairs + p];
      float ss = s[t * pairs + p];
      y[t * d + 2 * p] = x0 * cc - x1 * ss;
      y[t * d + 2 * p + 1] = x0 * ss + x1 * cc;
    }
  }
}

int main(void) {
  enum { T = 32, D = 32, P = D / 2 };
  float x[T * D], c[T * P], s[T * P], y[T * D], ref[T * D];
  int i, t, p, fail;
  uint64_t t0, t1;
  for (i = 0; i < T * D; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (t = 0; t < T; t++) {
    for (p = 0; p < P; p++) {
      float angle = (float)t * 0.01f + (float)p * 0.03125f;
      c[t * P + p] = cos_t(angle);
      s[t * P + p] = sin_t(angle);
    }
  }
  rope(x, c, s, ref, T, D);
  t0 = rd_cycles();
  rope(x, c, s, y, T, D);
  t1 = rd_cycles();
  fail = check_f("ah11_rope", y, ref, T * D);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah11_rope\n" : "PASS ah11_rope\n");
  return fail;
}
