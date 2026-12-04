#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static void mask_vec(float *s, int n) {
  int i, j;
  float ninf = -INFINITY;
  for (i = 0; i < n; i++) {
    j = i + 1;
    while (j < n) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
      vfloat32m4_t v = __riscv_vfmv_v_f_f32m4(ninf, vl);
      __riscv_vse32_v_f32m4(s + i * n + j, v, vl);
      j += (int)vl;
    }
  }
}

int main(void) {
  enum { N = 16 };
  float s[N * N], ref[N * N];
  int i, j, fail;
  uint64_t t0, t1;
  for (i = 0; i < N * N; i++)
    s[i] = ref[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < N; i++)
    for (j = i + 1; j < N; j++)
      ref[i * N + j] = -INFINITY;
  t0 = rd_cycles();
  mask_vec(s, N);
  t1 = rd_cycles();
  fail = check_f("ah12_causal_mask", s, ref, N * N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah12_causal_mask\n" : "PASS ah12_causal_mask\n");
  return fail;
}
