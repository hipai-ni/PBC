#include "coral_host.h"
#include "coral_vec.h"

#define SOFTMAX_BIAS (-5)

int main(void) {
  int32_t x[8] = {1, 3, 5, 2, 4, 0, 3, 5};
  int32_t y[8];
  int i, fail = 0;
  uint64_t t0, t1;
  t0 = rd_cycles();
  vec_add_vx_i32(x, SOFTMAX_BIAS, y, 8);
  t1 = rd_cycles();
  for (i = 0; i < 8; i++)
    if (y[i] != x[i] + SOFTMAX_BIAS)
      fail = 1;
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah18_delta\n" : "PASS ah18_delta\n");
  return fail;
}
