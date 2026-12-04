#include "coral_host.h"
#include "coral_vec.h"
#include <string.h>

static float neg_inf(void) {
  uint32_t u = 0xff800000u;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static void mask(float *s, int n) {
  int i, j;
  float ninf = neg_inf();
  for (i = 0; i < n; i++)
    for (j = i + 1; j < n; j++)
      s[i * n + j] = ninf;
}

int main(void) {
  enum { N = 16 };
  float s[N * N], ref[N * N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < N * N; i++)
    s[i] = ref[i] = (float)(i % 17 - 8) * 0.125f;
  mask(ref, N);
  t0 = rd_cycles();
  mask(s, N);
  t1 = rd_cycles();
  fail = check_f("ah12_causal_mask", s, ref, N * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah12_causal_mask\n" : "PASS ah12_causal_mask\n");
  return fail;
}
