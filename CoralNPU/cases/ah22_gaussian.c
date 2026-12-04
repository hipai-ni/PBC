#include "coral_host.h"
#include <stdint.h>

/* Polynomial log/sqrt/cos. libm does not fit the 8KB scalar ITCM. N stays 64. */
static float sqrt_t(float x) {
  float g;
  int i;
  if (x <= 0.f)
    return 0.f;
  g = x;
  for (i = 0; i < 10; i++)
    g = 0.5f * (g + x / g);
  return g;
}

static float log_t(float x) {
  float z, s;
  int n = 0;
  if (x <= 0.f)
    return -1e30f;
  while (x < 0.5f) {
    x *= 2.f;
    n++;
  }
  while (x > 1.5f) {
    x *= 0.5f;
    n--;
  }
  z = x - 1.f;
  s = z * (1.f - z * (0.5f - z * (1.f / 3.f - z * 0.25f)));
  return s - (float)n * 0.693147f;
}

static float cos_t(float x) {
  float x2;
  while (x > 6.2831853f)
    x -= 6.2831853f;
  while (x < 0.f)
    x += 6.2831853f;
  if (x > 3.14159265f)
    x = 6.2831853f - x;
  x2 = x * x;
  return 1.f - x2 * (0.5f - x2 * (1.f / 24.f - x2 / 720.f));
}

static uint32_t lcg(uint32_t *s) {
  *s = (*s * 1664525u + 1013904223u);
  return *s;
}

static float uniform01(uint32_t *s) {
  return (lcg(s) & 0x00FFFFFFu) / 16777216.f;
}

void gaussian_fp32(float *out, int n, uint32_t seed, float min_uniform) {
  int i;
  for (i = 0; i < n; i++) {
    uint32_t st = seed + (uint32_t)i * 747796405u + 2891336453u;
    float u1 = uniform01(&st);
    float u2 = uniform01(&st);
    if (u1 < min_uniform)
      u1 = min_uniform;
    out[i] = sqrt_t(-2.f * log_t(u1)) * cos_t(6.2831853f * u2);
  }
}

int main(void) {
  enum { N = 64 };
  float y[N];
  uint64_t t0, t1;
  int i, fail = 0;
  t0 = rd_cycles();
  gaussian_fp32(y, N, 12345u, 1e-7f);
  t1 = rd_cycles();
  for (i = 0; i < N; i++) {
    if (y[i] != y[i])
      fail = 1;
  }
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah22_gaussian\n" : "PASS ah22_gaussian\n");
  return fail;
}
