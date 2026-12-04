#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static void silu_ref(const float *x, float *y, int n) {
  int i;
  for (i = 0; i < n; i++) {
    float e = expf(-fabsf(x[i]));
    y[i] = x[i] >= 0.f ? x[i] / (1.f + e) : (x[i] * e) / (1.f + e);
  }
}

/* expf stays libm. The divide is 16-wide. */
static void silu_vec(const float *x, float *y, int n) {
  float ebuf[64];
  int i = 0;
  for (i = 0; i < n; i++)
    ebuf[i] = expf(-fabsf(x[i]));
  i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t xv = __riscv_vle32_v_f32m4(x + i, vl);
    vfloat32m4_t ev = __riscv_vle32_v_f32m4(ebuf + i, vl);
    vfloat32m4_t den = __riscv_vfadd_vf_f32m4(ev, 1.f, vl);
    vfloat32m4_t xe = __riscv_vfmul_vv_f32m4(xv, ev, vl);
    vbool8_t pos = __riscv_vmfge_vf_f32m4_b8(xv, 0.f, vl);
    vfloat32m4_t num = __riscv_vmerge_vvm_f32m4(xe, xv, pos, vl);
    __riscv_vse32_v_f32m4(y + i, __riscv_vfdiv_vv_f32m4(num, den, vl), vl);
    i += (int)vl;
  }
}

int main(void) {
  enum { N = 64 };
  float x[N], y[N], ref[N];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < N; i++)
    x[i] = (float)(i - N / 2) * 0.125f;
  silu_ref(x, ref, N);
  t0 = rd_cycles();
  silu_vec(x, y, N);
  t1 = rd_cycles();
  fail = check_f("ah03_ew_silu", y, ref, N);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah03_ew_silu\n" : "PASS ah03_ew_silu\n");
  return fail;
}
