#include "coral_host.h"
#include "coral_vec.h"

static void index_add_vec(float *out, const int *idx, const float *val, int n, int d) {
  int i;
  for (i = 0; i < n; i++)
    row_add_f32(out + idx[i] * d, val + i * d, d);
}

int main(void) {
  enum { ROWS = 16, DIM = 16, OROWS = 16 };
  float values[ROWS * DIM], y[OROWS * DIM], ref[OROWS * DIM];
  int idx[ROWS];
  int i, j, fail;
  uint64_t t0, t1;
  for (i = 0; i < ROWS * DIM; i++)
    values[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < OROWS * DIM; i++)
    y[i] = ref[i] = 0.f;
  for (i = 0; i < ROWS; i++)
    idx[i] = i % 7;
  for (i = 0; i < ROWS; i++)
    for (j = 0; j < DIM; j++)
      ref[idx[i] * DIM + j] += values[i * DIM + j];
  t0 = rd_cycles();
  index_add_vec(y, idx, values, ROWS, DIM);
  t1 = rd_cycles();
  fail = check_f("ah14_index_add", y, ref, OROWS * DIM);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah14_index_add\n" : "PASS ah14_index_add\n");
  return fail;
}
