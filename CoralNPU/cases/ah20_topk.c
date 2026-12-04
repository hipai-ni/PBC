#include "coral_host.h"

static void topk_multipass(const int32_t *x, int n, int k, int32_t *out_idx, int32_t *out_val) {
  int used[16];
  int p, i;
  for (i = 0; i < n; i++)
    used[i] = 0;
  {
    int32_t best_v = x[0];
    int best_i = 0;
    for (i = 1; i < n; i++) {
      if (x[i] > best_v) {
        best_v = x[i];
        best_i = i;
      }
    }
    out_idx[0] = best_i;
    out_val[0] = best_v;
    used[best_i] = 1;
  }
  for (p = 1; p < k; p++) {
    int32_t best_v = 0;
    int best_i = -1;
    for (i = 0; i < n; i++) {
      if (used[i])
        continue;
      if (x[i] > best_v) {
        best_v = x[i];
        best_i = i;
      }
    }
    out_idx[p] = best_i;
    out_val[p] = best_v;
    if (best_i >= 0)
      used[best_i] = 1;
  }
}

int main(void) {
  int32_t x[5] = {1, 5, 3, 4, 2};
  int32_t idx[2], val[2];
  uint64_t t0, t1;
  t0 = rd_cycles();
  topk_multipass(x, 5, 2, idx, val);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (idx[0] != 1 || val[0] != 5 || idx[1] != 3 || val[1] != 4) {
    printf("FAIL ah20_topk got=%d,%d,%d,%d\n", idx[0], val[0], idx[1], val[1]);
    return 1;
  }
  printf("PASS ah20_topk\n");
  return 0;
}
