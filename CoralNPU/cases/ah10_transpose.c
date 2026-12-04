#include "coral_host.h"
#include "coral_vec.h"

static void transpose_ref(const float *in, float *out, int M, int K) {
  int m, k;
  for (m = 0; m < M; m++)
    for (k = 0; k < K; k++)
      out[k * M + m] = in[m * K + k];
}

static void transpose_vec(const float *in, float *out, int M, int K) {
  int m, k;
  for (m = 0; m < M; m++) {
    k = 0;
    while (k < K) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(K - k));
      vfloat32m4_t v = __riscv_vle32_v_f32m4(in + m * K + k, vl);
      __riscv_vsse32_v_f32m4(out + k * M + m, (ptrdiff_t)M * (ptrdiff_t)sizeof(float), v, vl);
      k += (int)vl;
    }
  }
}

int main(void) {
  enum { R = 32, C = 32 };
  float x[R * C], y[R * C], ref[R * C];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)i * 0.125f;
  transpose_ref(x, ref, R, C);
  t0 = rd_cycles();
  transpose_vec(x, y, R, C);
  t1 = rd_cycles();
  fail = check_f("ah10_transpose", y, ref, R * C);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah10_transpose\n" : "PASS ah10_transpose\n");
  return fail;
}
