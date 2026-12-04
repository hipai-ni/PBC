#include "coral_host.h"
#include "coral_vec.h"

int main(void) {
  int32_t Q[4] = {4, 0, 0, 4};
  int32_t K[4] = {4, 0, 0, 2};
  int32_t S[4];
  int i, j, fail = 0;
  uint64_t t0, t1;
  int32_t expect[4] = {8, 0, 0, 4};
  t0 = rd_cycles();
  for (i = 0; i < 2; i++) {
    for (j = 0; j < 2; j++) {
      uint32_t dot = vec_dot_u32((const uint32_t *)(Q + i * 2), (const uint32_t *)(K + j * 2), 2);
      S[i * 2 + j] = (int32_t)(dot >> 1);
    }
  }
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  for (i = 0; i < 4; i++)
    if (S[i] != expect[i])
      fail = 1;
  if (fail)
    printf("FAIL ah25_dot %d %d %d %d\n", S[0], S[1], S[2], S[3]);
  else
    printf("PASS ah25_dot\n");
  return fail;
}
