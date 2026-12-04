#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

static void softmax_ref(const float *in, float *out, int rows, int cols) {
  int r, c;
  for (r = 0; r < rows; r++) {
    const float *row = in + r * cols;
    float *orow = out + r * cols;
    float tmax = -INFINITY, tsum = 0.f;
    for (c = 0; c < cols; c++)
      tmax = fmaxf(tmax, row[c]);
    for (c = 0; c < cols; c++) {
      orow[c] = expf(row[c] - tmax);
      tsum += orow[c];
    }
    for (c = 0; c < cols; c++)
      orow[c] /= tsum;
  }
}

static void softmax_vec(const float *in, float *out, int rows, int cols) {
  int r, c;
  for (r = 0; r < rows; r++) {
    const float *row = in + r * cols;
    float *orow = out + r * cols;
    float tmax = vec_max_f32(row, cols);
    float tsum;
    for (c = 0; c < cols; c++)
      orow[c] = expf(row[c] - tmax);
    tsum = vec_sum_f32(orow, cols);
    c = 0;
    while (c < cols) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
      vfloat32m4_t v = __riscv_vle32_v_f32m4(orow + c, vl);
      __riscv_vse32_v_f32m4(orow + c, __riscv_vfdiv_vf_f32m4(v, tsum, vl), vl);
      c += (int)vl;
    }
  }
}

int main(void) {
  enum { R = 4, C = 16 };
  float x[R * C], y[R * C], ref[R * C];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  softmax_ref(x, ref, R, C);
  t0 = rd_cycles();
  softmax_vec(x, y, R, C);
  t1 = rd_cycles();
  fail = check_f("ah18_safety_softmax", y, ref, R * C);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah18_safety_softmax\n" : "PASS ah18_safety_softmax\n");
  return fail;
}
