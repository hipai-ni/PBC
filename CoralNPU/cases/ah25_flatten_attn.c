#include "coral_host.h"
#include "coral_vec.h"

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

int flatten_attn_i32(const int32_t *Q, const int32_t *K, const int32_t *V, int32_t *O, int n, int d, int scale_shift) {
  int i, j, k, sh;
  int32_t S[8], P[8], mx, sum;
  if (n > 8 || d > 8)
    return 2;
  for (i = 0; i < n; i++) {
    mx = 0;
    for (j = 0; j < n; j++) {
      uint32_t dot = vec_dot_u32((const uint32_t *)(Q + i * d), (const uint32_t *)(K + j * d), d);
      S[j] = (int32_t)(dot >> scale_shift);
      if (j == 0 || S[j] > mx)
        mx = S[j];
    }
    sum = 0;
    for (j = 0; j < n; j++) {
      P[j] = w_shift(mx - S[j]);
      sum += P[j];
    }
    sh = norm_shift(sum);
    for (j = 0; j < n; j++)
      P[j] = P[j] >> sh;
    k = 0;
    while (k < d) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(d - k));
      vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
      for (j = 0; j < n; j++) {
        vint32m1_t v = __riscv_vle32_v_i32m1(V + j * d + k, vl);
        vint32m1_t p = __riscv_vmul_vx_i32m1(v, P[j], vl);
        acc = __riscv_vadd_vv_i32m1(acc, p, vl);
      }
      __riscv_vse32_v_i32m1(O + i * d + k, acc, vl);
      k += (int)vl;
    }
  }
  return 0;
}

int main(void) {
  int32_t Q[4] = {4, 0, 0, 4};
  int32_t K[4] = {4, 0, 0, 2};
  int32_t V[4] = {1, 2, 3, 4};
  int32_t O[4];
  uint64_t t0, t1;
  int rc;
  t0 = rd_cycles();
  rc = flatten_attn_i32(Q, K, V, O, 2, 2, 1);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (rc != 0 || O[0] != 66304 || O[1] != 132096 || O[2] != 200704 || O[3] != 270336) {
    printf("FAIL ah25 %d [%d %d %d %d]\n", rc, O[0], O[1], O[2], O[3]);
    return 1;
  }
  printf("PASS ah25_flatten_attn\n");
  return 0;
}
