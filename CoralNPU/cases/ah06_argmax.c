#include "coral_host.h"
#include "coral_vec.h"

static void argmax_vec(const float *in, int *idx, int rows, int cols) {
  int r, c;
  for (r = 0; r < rows; r++) {
    const float *row = in + r * cols;
    float mv = vec_max_f32(row, cols);
    idx[r] = 0;
    for (c = 0; c < cols; c++) {
      if (row[c] == mv) {
        idx[r] = c;
        break;
      }
    }
  }
}

int main(void) {
  enum { R = 8, C = 8 };
  float x[R * C];
  int idx[R], ref[R];
  int i, r, c, fail = 0;
  uint64_t t0, t1;
  for (i = 0; i < R * C; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (r = 0; r < R; r++) {
    int best = 0;
    float mv = x[r * C];
    for (c = 1; c < C; c++) {
      float v = x[r * C + c];
      if (v > mv) {
        mv = v;
        best = c;
      }
    }
    ref[r] = best;
  }
  t0 = rd_cycles();
  argmax_vec(x, idx, R, C);
  t1 = rd_cycles();
  for (r = 0; r < R; r++)
    if (idx[r] != ref[r])
      fail = 1;
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah06_argmax\n" : "PASS ah06_argmax\n");
  return fail;
}
