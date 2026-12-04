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

static void rope_ref(const float *x, const float *c, const float *s, float *y, int n, int d) {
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

static void rope_vec(const float *x, const float *c, const float *s, float *y, int n, int d) {
  int t, pairs = d / 2;
  ptrdiff_t stride = (ptrdiff_t)(2 * sizeof(float));
  for (t = 0; t < n; t++) {
    int p = 0;
    while (p < pairs) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(pairs - p));
      vfloat32m4_t x0 = __riscv_vlse32_v_f32m4(x + t * d + 2 * p, stride, vl);
      vfloat32m4_t x1 = __riscv_vlse32_v_f32m4(x + t * d + 2 * p + 1, stride, vl);
      vfloat32m4_t cv = __riscv_vle32_v_f32m4(c + t * pairs + p, vl);
      vfloat32m4_t sv = __riscv_vle32_v_f32m4(s + t * pairs + p, vl);
      vfloat32m4_t y0 = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(x0, cv, vl),
                                              __riscv_vfmul_vv_f32m4(x1, sv, vl), vl);
      vfloat32m4_t y1 = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(x0, sv, vl),
                                              __riscv_vfmul_vv_f32m4(x1, cv, vl), vl);
      __riscv_vsse32_v_f32m4(y + t * d + 2 * p, stride, y0, vl);
      __riscv_vsse32_v_f32m4(y + t * d + 2 * p + 1, stride, y1, vl);
      p += (int)vl;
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
  rope_ref(x, c, s, ref, T, D);
  t0 = rd_cycles();
  rope_vec(x, c, s, y, T, D);
  t1 = rd_cycles();
  fail = check_f("ah11_rope", y, ref, T * D);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah11_rope\n" : "PASS ah11_rope\n");
  return fail;
}
