#include "coral_host.h"

static int32_t w_shift(int32_t gap) {
  if (gap <= 0)
    return (int32_t)(1u << 16);
  if (gap >= 16)
    return 0;
  return (int32_t)((1u << 16) >> gap);
}

static uint64_t udiv_sl(uint64_t n, uint64_t d) {
  uint64_t q = 0, r = 0;
  int i;
  if (d == 0)
    return 0;
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((n >> i) & 1ull);
    if (r >= d) {
      r -= d;
      q |= (1ull << i);
    }
  }
  return q;
}

static int32_t qnorm(int32_t h, int32_t rs) {
  if (rs <= 0)
    return 0;
  return (int32_t)udiv_sl(((uint64_t)(uint32_t)h) << 16, (uint64_t)(uint32_t)rs);
}

static int32_t tanh_i(int32_t x) {
  uint32_t ax = (x < 0) ? (uint32_t)(-(int64_t)x) : (uint32_t)x;
  uint32_t y = (ax >> 3) ? 7u : ax;
  return (x < 0) ? -(int32_t)y : (int32_t)y;
}

static void sinkhorn_i(int32_t *h) {
  int it;
  for (it = 0; it < 20; it++) {
    int32_t rs0 = h[0] + h[1];
    int32_t rs1 = h[2] + h[3];
    int32_t cs0, cs1;
    h[0] = qnorm(h[0], rs0);
    h[1] = qnorm(h[1], rs0);
    h[2] = qnorm(h[2], rs1);
    h[3] = qnorm(h[3], rs1);
    cs0 = h[0] + h[2];
    cs1 = h[1] + h[3];
    h[0] = qnorm(h[0], cs0);
    h[2] = qnorm(h[2], cs0);
    h[1] = qnorm(h[1], cs1);
    h[3] = qnorm(h[3], cs1);
  }
}

void mhc_i(const int32_t *x, int32_t *y, const int32_t *logits, int d) {
  int32_t h[4];
  int32_t mx;
  int j, di;
  mx = logits[0];
  for (j = 1; j < 4; j++)
    if (logits[j] > mx)
      mx = logits[j];
  for (j = 0; j < 4; j++)
    h[j] = w_shift(mx - logits[j]);
  sinkhorn_i(h);
  for (di = 0; di < d; di++) {
    int32_t x0 = x[di];
    int32_t x1 = x[d + di];
    int32_t mix0 = (int32_t)(((int64_t)h[0] * x0 + (int64_t)h[1] * x1) >> 16);
    int32_t mix1 = (int32_t)(((int64_t)h[2] * x0 + (int64_t)h[3] * x1) >> 16);
    int32_t f0 = tanh_i(mix0);
    int32_t f1 = tanh_i(mix1);
    int32_t o0 = (int32_t)(((int64_t)h[0] * f0 + (int64_t)h[2] * f0) >> 16);
    int32_t o1 = (int32_t)(((int64_t)h[1] * f1 + (int64_t)h[3] * f1) >> 16);
    y[di] = mix0 + o0;
    y[d + di] = mix1 + o1;
  }
}

int main(void) {
  int32_t x[8] = {1, 1, 1, 1, 3, 3, 3, 3};
  int32_t logits[4] = {1, -2, 3, -1};
  int32_t y[8];
  int i;
  uint64_t t0, t1;
  t0 = rd_cycles();
  mhc_i(x, y, logits, 4);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  for (i = 0; i < 4; i++) {
    if (y[i] != 3) {
      printf("FAIL ah29_mhc y0 %d %d\n", i, y[i]);
      return 1;
    }
    if (y[4 + i] != 1) {
      printf("FAIL ah29_mhc y1 %d %d\n", i, y[4 + i]);
      return 1;
    }
  }
  printf("PASS ah29_mhc\n");
  return 0;
}
