#include "coral_host.h"

static int32_t w_shift(int32_t gap) {
  if (gap <= 0)
    return (int32_t)(1u << 16);
  if (gap >= 16)
    return 0;
  return (int32_t)((1u << 16) >> gap);
}

static int norm_shift(int32_t sum) {
  uint32_t v;
  int s;
  if (sum <= 1)
    return 0;
  v = (uint32_t)sum;
  s = 0;
  while (v > 1) {
    v >>= 1;
    s++;
  }
  if (s <= 16)
    return 0;
  return s - 16;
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

static uint32_t rem_sl(uint32_t n, uint32_t d) {
  uint32_t q;
  if (d == 0)
    return 0;
  if ((d & (d - 1u)) == 0)
    return n & (d - 1u);
  q = (uint32_t)udiv_sl(n, d);
  return n - q * d;
}

static int sqrt_shift(int d) {
  uint32_t v;
  int s = 0;
  if (d <= 1)
    return 0;
  v = (uint32_t)d;
  while (v > 1) {
    v >>= 1;
    s++;
  }
  return s >> 1;
}

static int32_t sigmoid_q(int32_t z) {
  int32_t mx = (z > 0) ? z : 0;
  int32_t w0 = w_shift(mx - z);
  int32_t w1 = w_shift(mx);
  int sh = norm_shift(w0 + w1);
  return w0 >> sh;
}

void engram_i(const int32_t *hash_ids, const int32_t *emb, const int32_t *hidden, int32_t *out,
              int b, int l, int vocab, int d) {
  int bi, li, di;
  int zsh = sqrt_shift(d);
  for (bi = 0; bi < b; bi++) {
    for (li = 0; li < l; li++) {
      uint32_t hid = rem_sl((uint32_t)hash_ids[bi * l + li], (uint32_t)vocab);
      for (di = 0; di < d; di++) {
        int32_t e = emb[hid * (uint32_t)d + (uint32_t)di];
        int32_t h = hidden[(bi * l + li) * d + di];
        int32_t z = (int32_t)(((int64_t)e * h) >> zsh);
        int32_t gate = sigmoid_q(z);
        out[(bi * l + li) * d + di] = (int32_t)(((int64_t)gate * e) >> 16) + h;
      }
    }
  }
}

int main(void) {
  int32_t hash_a[1] = {1}, emb_a[2] = {9, 2}, hid_a[1] = {0}, out_a[1];
  int32_t hash_b[1] = {0}, emb_b[1] = {-4}, hid_b[1] = {2}, out_b[1];
  int32_t hash_c[1] = {11}, emb_c[3] = {0, 0, 5}, hid_c[1] = {0}, out_c[1];
  uint64_t t0, t1;
  t0 = rd_cycles();
  engram_i(hash_a, emb_a, hid_a, out_a, 1, 1, 2, 1);
  engram_i(hash_b, emb_b, hid_b, out_b, 1, 1, 1, 1);
  engram_i(hash_c, emb_c, hid_c, out_c, 1, 1, 3, 1);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (out_a[0] != 1) {
    printf("FAIL ah30_engram half %d\n", out_a[0]);
    return 1;
  }
  if (out_b[0] != 1) {
    printf("FAIL ah30_engram neg %d\n", out_b[0]);
    return 1;
  }
  if (out_c[0] != 2) {
    printf("FAIL ah30_engram rem %d\n", out_c[0]);
    return 1;
  }
  printf("PASS ah30_engram\n");
  return 0;
}
