#include "coral_host.h"
#include "coral_vec.h"

static int32_t dot2(const int32_t *a, const int32_t *b) {
  return (int32_t)vec_dot_u32((const uint32_t *)a, (const uint32_t *)b, 2);
}

int main(void) {
  const int32_t Q[2] = {1, 0};
  const int32_t K0[2] = {1, 0};
  const int32_t K1[2] = {0, 1};
  const int32_t V[2][2] = {{2, 4}, {6, 8}};
  int32_t s0, s1, O0, O1;
  int idx;
  uint64_t t0, t1;
  t0 = rd_cycles();
  s0 = dot2(Q, K0);
  s1 = dot2(Q, K1);
  idx = (s1 > s0) ? 1 : 0;
  O0 = V[idx][0];
  O1 = V[idx][1];
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf("O=%d,%d\n", O0, O1);
  if (O0 != 2 || O1 != 4) {
    printf("FAIL\n");
    return 1;
  }
  printf("PASS ah26_kvcache_attn\n");
  return 0;
}
