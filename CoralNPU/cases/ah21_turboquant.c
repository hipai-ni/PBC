#include "coral_host.h"

static uint32_t lcg(uint32_t *s) {
  *s = *s * 1664525u + 1013904223u;
  return *s;
}

static int floor_log2_u(uint32_t v) {
  int s = 0;
  if (v <= 1)
    return 0;
  while (v > 1) {
    v >>= 1;
    s++;
  }
  return s;
}

void turboquant_i(const int32_t *in, int32_t *out, int n, int d, int levels, uint32_t seed) {
  int row, j, qshift, q;
  int32_t rot[8];
  int32_t smin, smax;
  uint32_t st;
  if (d > 8 || levels < 2)
    return;
  for (row = 0; row < n; row++) {
    st = seed + (uint32_t)row * 2654435761u;
    smin = 0;
    smax = 0;
    for (j = 0; j < d; j++) {
      uint32_t r = lcg(&st);
      int32_t v = in[row * d + j];
      rot[j] = (r & 1u) ? v : -v;
      if (j == 0 || rot[j] < smin)
        smin = rot[j];
      if (j == 0 || rot[j] > smax)
        smax = rot[j];
    }
    qshift = floor_log2_u((uint32_t)(smax - smin));
    qshift = (qshift > 2) ? (qshift - 2) : 0;
    for (j = 0; j < d; j++) {
      q = (rot[j] - smin) >> qshift;
      if (q < 0)
        q = 0;
      if (q >= levels)
        q = levels - 1;
      out[row * d + j] = smin + (q << qshift);
    }
  }
}

int main(void) {
  int32_t in[2] = {2, 6};
  int32_t out[2];
  uint64_t t0, t1;
  t0 = rd_cycles();
  turboquant_i(in, out, 1, 2, 4, 1u);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (out[0] != -2 || out[1] != 4) {
    printf("FAIL ah21_turboquant %d %d\n", out[0], out[1]);
    return 1;
  }
  printf("PASS ah21_turboquant\n");
  return 0;
}
