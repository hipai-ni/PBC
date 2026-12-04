#include "coral_host.h"
#include "coral_vec.h"

static void reduce_ref(const float *in, float *out, int rows, int cols) {
  int r, c;
  for (r = 0; r < rows; r++) {
    float sum = 0.f;
    for (c = 0; c < cols; c++)
      sum += in[r * cols + c];
    out[r] = sum;
  }
}

static void reduce_vec(const float *in, float *out, int rows, int cols) {
  int r;
  for (r = 0; r < rows; r++)
    out[r] = vec_sum_f32(in + r * cols, cols);
}

int main(void) {
  enum { R = 32, C = 32 };
  float x[R * C], y[R], ref[R];
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  reduce_ref(x, ref, R, C);
  t0 = rd_cycles();
  reduce_vec(x, y, R, C);
  t1 = rd_cycles();
  fail = check_f("ah05_reduce", y, ref, R);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah05_reduce\n" : "PASS ah05_reduce\n");
  return fail;
}
