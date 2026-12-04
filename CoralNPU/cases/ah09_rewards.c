#include "coral_host.h"

static uint64_t udiv_sl(uint64_t n, uint64_t d) {
  uint64_t q = 0, r = 0;
  int i;
  if (d == 0)
    return 0;
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((n >> i) & 1ull);
    if (r >= d) {
      r = r - d;
      q = q | (1ull << i);
    }
  }
  return q;
}

static int64_t div0_sl(int64_t n, int64_t d) {
  int neg = 0;
  uint64_t un, ud, q;
  if (d == 0)
    return 0;
  if (n < 0) {
    neg ^= 1;
    un = (uint64_t)(~n) + 1ull;
  } else {
    un = (uint64_t)n;
  }
  if (d < 0) {
    neg ^= 1;
    ud = (uint64_t)(~d) + 1ull;
  } else {
    ud = (uint64_t)d;
  }
  q = udiv_sl(un, ud);
  if (!neg)
    return (int64_t)q;
  return (int64_t)(~q + 1ull);
}

void rewards_i(const int32_t *scores, int32_t *rewards, int g) {
  int i, shift;
  int32_t mean, var;
  int64_t sum = 0, vsum = 0;
  uint32_t v;
  for (i = 0; i < g; i++)
    sum += scores[i];
  mean = (int32_t)div0_sl(sum, g);
  for (i = 0; i < g; i++) {
    int64_t d = (int64_t)scores[i] - mean;
    vsum += d * d;
  }
  var = (int32_t)div0_sl(vsum, g);
  shift = 0;
  if (var > 1) {
    v = (uint32_t)var;
    while (v > 1) {
      v >>= 1;
      shift++;
    }
    shift >>= 1;
  }
  for (i = 0; i < g; i++) {
    int32_t d = scores[i] - mean;
    if (shift)
      d >>= shift;
    rewards[i] = d;
  }
}

int main(void) {
  int32_t s[2] = {1, 3};
  int32_t r[2];
  uint64_t t0, t1;
  t0 = rd_cycles();
  rewards_i(s, r, 2);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (r[0] != -1 || r[1] != 1) {
    printf("FAIL ah09_rewards %d %d\n", r[0], r[1]);
    return 1;
  }
  {
    int32_t odd[3] = {1, 2, 3};
    int32_t odd_r[3];
    int32_t neg[2] = {-5, 1};
    int32_t neg_r[2];
    rewards_i(odd, odd_r, 3);
    if (odd_r[0] != -1 || odd_r[1] != 0 || odd_r[2] != 1) {
      printf("FAIL ah09_rewards g3 %d %d %d\n", odd_r[0], odd_r[1], odd_r[2]);
      return 1;
    }
    rewards_i(neg, neg_r, 2);
    if (neg_r[0] != -2 || neg_r[1] != 1) {
      printf("FAIL ah09_rewards neg %d %d\n", neg_r[0], neg_r[1]);
      return 1;
    }
  }
  printf("PASS ah09_rewards\n");
  return 0;
}
