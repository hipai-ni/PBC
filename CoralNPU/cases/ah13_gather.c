#include "coral_host.h"
#include "coral_vec.h"

static void gather_vec(const float *table, const int *idx, float *out, int n, int d) {
  int i;
  for (i = 0; i < n; i++)
    row_copy_f32(table + idx[i] * d, out + i * d, d);
}

int main(void) {
  enum { ROWS = 32, DIM = 32, TROWS = 64 };
  float table[TROWS * DIM], y[ROWS * DIM], ref[ROWS * DIM];
  int idx[ROWS];
  int i, j, fail;
  uint64_t t0, t1;
  for (i = 0; i < TROWS * DIM; i++)
    table[i] = (float)(i % 17 - 8) * 0.125f;
  for (i = 0; i < ROWS; i++)
    idx[i] = (i * 7) % TROWS;
  for (i = 0; i < ROWS; i++)
    for (j = 0; j < DIM; j++)
      ref[i * DIM + j] = table[idx[i] * DIM + j];
  t0 = rd_cycles();
  gather_vec(table, idx, y, ROWS, DIM);
  t1 = rd_cycles();
  fail = check_f("ah13_gather", y, ref, ROWS * DIM);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah13_gather\n" : "PASS ah13_gather\n");
  return fail;
}
