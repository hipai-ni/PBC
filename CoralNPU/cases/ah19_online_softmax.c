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

void online_softmax_i(const int32_t *in, int32_t *out, int cols, int chunk) {
  int base, i, first = 1;
  int32_t m = 0, sum;
  int sh;
  for (base = 0; base < cols; base += chunk) {
    int nc = chunk;
    int32_t mx, m_new, d;
    int j;
    if (nc > cols - base)
      nc = cols - base;
    mx = in[base];
    for (i = 1; i < nc; i++)
      if (in[base + i] > mx)
        mx = in[base + i];
    if (first) {
      m_new = mx;
      first = 0;
      d = 0;
    } else {
      m_new = (mx > m) ? mx : m;
      d = m_new - m;
    }
    if (d > 0) {
      for (j = 0; j < base; j++)
        out[j] = (d >= 16) ? 0 : (out[j] >> d);
    }
    for (i = 0; i < nc; i++)
      out[base + i] = w_shift(m_new - in[base + i]);
    m = m_new;
  }
  sum = 0;
  for (i = 0; i < cols; i++)
    sum += out[i];
  sh = norm_shift(sum);
  for (i = 0; i < cols; i++)
    out[i] = out[i] >> sh;
}

int main(void) {
  int32_t in[4] = {5, 3, 1, 0};
  int32_t out[4];
  uint64_t t0, t1;
  t0 = rd_cycles();
  online_softmax_i(in, out, 4, 2);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (out[0] != 65536 || out[1] != 16384 || out[2] != 4096 || out[3] != 2048) {
    printf("FAIL ah19_online_softmax %d %d %d %d\n", out[0], out[1], out[2], out[3]);
    return 1;
  }
  printf("PASS ah19_online_softmax\n");
  return 0;
}
