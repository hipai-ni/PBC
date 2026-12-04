#include "coral_host.h"
#include "coral_vec.h"

int main(void) {
  enum { N = 64 };
  int32_t a[N], b[N], y[N];
  int i, fail = 0;
  uint64_t t0, t1;
  for (i = 0; i < N; i++) {
    a[i] = i;
    b[i] = 1;
  }
  t0 = rd_cycles();
  vec_add_i32(a, b, y, N);
  t1 = rd_cycles();
  for (i = 0; i < N; i++)
    if (y[i] != i + 1)
      fail = 1;
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah01_ew_add\n" : "PASS ah01_ew_add\n");
  return fail;
}
