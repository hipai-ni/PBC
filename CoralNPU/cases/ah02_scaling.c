#include "coral_host.h"
#include "coral_vec.h"

static void scaling_ref(const float *in, float *out, int n, float scale) {
  int i;
  for (i = 0; i < n; i++)
    out[i] = in[i] * scale;
}

int main(void) {
  enum { N = 64 };
  float x[N], y[N], ref[N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < N; i++)
    x[i] = (float)(i % 17 - 8) * 0.25f;
  scaling_ref(x, ref, N, 0.5f);
  t0 = rd_cycles();
  vec_scale_f32(x, y, N, 0.5f);
  t1 = rd_cycles();
  fail = check_f("ah02_scaling", y, ref, N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah02_scaling\n" : "PASS ah02_scaling\n");
  return fail;
}
