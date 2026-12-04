#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static float silu_one(float a) {
  float e = expf(-fabsf(a));
  return a >= 0.f ? a / (1.f + e) : (a * e) / (1.f + e);
}

static void swiglu_ref(const float *a, const float *b, float *y, int n) {
  int i;
  for (i = 0; i < n; i++)
    y[i] = silu_one(a[i]) * b[i];
}

static void swiglu_vec(const float *a, const float *b, float *y, int n) {
  float s[64];
  int i;
  for (i = 0; i < n; i++)
    s[i] = silu_one(a[i]);
  vec_mul_f32(s, b, y, n);
}

int main(void) {
  enum { N = 64 };
  float a[N], b[N], y[N], ref[N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < N; i++) {
    a[i] = (float)(i % 17 - 8) * 0.25f;
    b[i] = (float)(i % 11 - 5) * 0.125f;
  }
  swiglu_ref(a, b, ref, N);
  t0 = rd_cycles();
  swiglu_vec(a, b, y, N);
  t1 = rd_cycles();
  fail = check_f("ah04_swiglu", y, ref, N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah04_swiglu\n" : "PASS ah04_swiglu\n");
  return fail;
}
