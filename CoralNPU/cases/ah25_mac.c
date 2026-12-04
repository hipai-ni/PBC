#include "coral_host.h"
#include "coral_vec.h"

int main(void) {
  int32_t P[4] = {65536, 256, 4096, 65536};
  int32_t V[4] = {1, 2, 3, 4};
  int32_t O[4];
  int i, j, k, fail = 0;
  uint64_t t0, t1;
  t0 = rd_cycles();
  for (i = 0; i < 2; i++) {
    for (k = 0; k < 2; k++) {
      int32_t acc = 0;
      for (j = 0; j < 2; j++)
        acc += V[j * 2 + k] * P[i * 2 + j];
      O[i * 2 + k] = acc;
    }
  }
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (O[0] != 66304 || O[1] != 132096 || O[2] != 200704 || O[3] != 270336)
    fail = 1;
  printf(fail ? "FAIL ah25_mac\n" : "PASS ah25_mac\n");
  return fail;
}
