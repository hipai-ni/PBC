#include "coral_host.h"
#include "coral_vec.h"

static int flo_u(uint32_t v) {
  int i;
  if (v == 0)
    return -1;
  for (i = 31; i >= 0; i--)
    if ((v >> i) & 1u)
      return i;
  return -1;
}

void block_scale_i(const int32_t *x, int n, int32_t *scale, int32_t *y) {
  uint32_t amax = 0;
  int i, e, sh;
  for (i = 0; i < n; i++) {
    int32_t s = x[i];
    uint32_t a = (uint32_t)(s < 0 ? -s : s);
    if (a > amax)
      amax = a;
  }
  e = flo_u(amax);
  *scale = (e < 0) ? (int32_t)0xffffffffu : e;
  sh = (e < 0 || e > 30) ? 0 : (30 - e);
  vec_sll_i32(x, y, n, (uint32_t)sh);
}

int main(void) {
  int32_t x[4] = {1, 6, 3, 2};
  int32_t y[4];
  int32_t scale;
  uint64_t t0, t1;
  t0 = rd_cycles();
  block_scale_i(x, 4, &scale, y);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (scale != 2 || y[0] != 0x10000000 || y[1] != 0x60000000 || y[2] != 0x30000000 || y[3] != 0x20000000) {
    printf("FAIL ah31 %d %d %d %d %d\n", scale, y[0], y[1], y[2], y[3]);
    return 1;
  }
  printf("PASS ah31_block_scale\n");
  return 0;
}
