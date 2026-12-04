#include "coral_host.h"

/* Prefix sum is a chain. The lanes cannot start the next add early. */
void cumsum(const int32_t *x, int32_t *y, int n) {
  int i;
  uint32_t acc = 0;
  for (i = 0; i < n; i++) {
    acc += (uint32_t)x[i];
    y[i] = (int32_t)acc;
  }
}

int main(void) {
  int32_t x[4] = {1, 2, 3, -1};
  int32_t y[4];
  uint64_t t0, t1;
  t0 = rd_cycles();
  cumsum(x, y, 4);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (y[0] != 1 || y[1] != 3 || y[2] != 6 || y[3] != 5) {
    printf("FAIL ah07_cumsum\n");
    return 1;
  }
  printf("PASS ah07_cumsum\n");
  return 0;
}
