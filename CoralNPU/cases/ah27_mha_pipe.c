#include <stdint.h>
#include <riscv_vector.h>
#include "coral_host.h"

/* Four x batches of ah27_mha. Tensor-first schedule.
 * Same fixture each batch: x=1, identity Wq/Wk/Wo, Wv=0,
 * K tokens 1..6 = 1, V token 0 = 1. y[i]=1, sum=-4.
 * While any batch has a tensor launch ready, only that launch is issued.
 * Vector and scalar run when the tensor core has nothing ready. */

#define NB 4

static uint32_t mha_x[NB][32];
static uint32_t mha_wq[1024];
static uint32_t mha_wk[1024];
static uint32_t mha_wv[1024];
static uint32_t mha_wo[1024];
static uint32_t k_cache[NB][2][8][16];
static uint32_t v_cache[NB][2][8][16];
static uint32_t mha_q[NB][32];
static uint32_t mha_qk[NB][16];
static int32_t mha_scaled[NB][16];
static int32_t mha_max[NB][2];
static int32_t mha_work[NB][16];
static int32_t mha_sum[NB][2];
static int32_t mha_norm[NB][16];
static int32_t mha_attn[NB][32];
static int32_t mha_y[NB][32];
static float ta[16] __attribute__((aligned(16)));
static float tb[16] __attribute__((aligned(16)));
static float tr[16] __attribute__((aligned(16)));
static int cur_q[NB], cur_k[NB], cur_v[NB], cur_qk[NB], cur_pv[NB], cur_o[NB];
static int cur_vec[NB], cur_sc[NB];

static uint32_t mtype_value(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return ((tm & 0x3fffu) << 10) | ((tk & 7u) << 5) | (mtwiden & 3u);
}
static void msetmtype(uint32_t mtype, uint32_t vtype) {
  register uint32_t a0_arg asm("a0") = mtype;
  register uint32_t a1_arg asm("a1") = vtype;
  asm volatile(".insn r 0b1010111, 0b111, 0b1000010, x0, a0, a1" :: "r"(a0_arg), "r"(a1_arg));
}
static void msettn(uint32_t avl) {
  register uint32_t a0_arg asm("a0") = avl;
  register uint32_t t0_out asm("t0");
  asm volatile(".insn r 0b1010111, 0b111, 0b1000100, t0, a0, x0" : "=r"(t0_out) : "r"(a0_arg));
}
static void vtzero(void) {
  msetmtype(mtype_value(16, 1, 1), 0xD2u);
  msettn(16);
  asm volatile(".word 0x43e06057" ::: "memory");
}
static void vtfmm_row(const float *a, const float *b) {
  msetmtype(mtype_value(2, 1, 1), 0xD2u);
  msettn(16);
  asm volatile("vle32.v v8, (%0)" :: "r"(a) : "v8", "v9", "v10", "v11", "memory");
  asm volatile("vle32.v v16, (%0)" :: "r"(b) : "v16", "v17", "v18", "v19", "memory");
  msettn(2);
  asm volatile(".word 0xf2881077" ::: "memory");
}
static void read_row(uint32_t row, float *dst) {
  msetmtype(mtype_value(16, 1, 1), 0xD2u);
  msettn(16);
  register uint32_t a0_arg asm("a0") = row;
  asm volatile(".word 0x43f56257" :: "r"(a0_arg) : "v4", "v5", "v6", "v7", "memory");
  asm volatile("vse32.v v4, (%0)" :: "r"(dst) : "memory");
}
static void fma2(float av, float b0v, float b1v) {
  ta[0] = av;
  tb[0] = b0v;
  tb[1] = b1v;
  vtfmm_row(ta, tb);
}
static void zero_ab(void) {
  int i;
  for (i = 0; i < 16; i++) {
    ta[i] = 0.f;
    tb[i] = 0.f;
  }
}
static void mac_uuu(int klen, const uint32_t *a, int as,
                    const uint32_t *b0, int b0s, const uint32_t *b1, int b1s,
                    uint32_t *y0, uint32_t *y1) {
  int k;
  zero_ab();
  vtzero();
  for (k = 0; k < klen; k++)
    fma2((float)a[k * as], (float)b0[k * b0s], (float)b1[k * b1s]);
  read_row(0, tr);
  *y0 = (uint32_t)tr[0];
  *y1 = (uint32_t)tr[1];
}
static void mac_suu(int klen, const int32_t *a, int as,
                    const uint32_t *b0, int b0s, const uint32_t *b1, int b1s,
                    int32_t *y0, int32_t *y1) {
  int k;
  zero_ab();
  vtzero();
  for (k = 0; k < klen; k++)
    fma2((float)a[k * as], (float)b0[k * b0s], (float)b1[k * b1s]);
  read_row(0, tr);
  *y0 = (int32_t)tr[0];
  *y1 = (int32_t)tr[1];
}

static int tensor_ready(int b) {
  if (cur_q[b] < 16 || cur_k[b] < 16 || cur_v[b] < 16 || cur_qk[b] < 8)
    return 1;
  if (cur_pv[b] < 8)
    return cur_sc[b] >= 1;
  if (cur_pv[b] < 16)
    return cur_sc[b] >= 2;
  return cur_o[b] < 16;
}
static int vector_ready(int b) {
  if (cur_vec[b] >= 2)
    return 0;
  return cur_qk[b] >= (cur_vec[b] + 1) * 4;
}
static int scalar_ready(int b) {
  return cur_sc[b] < cur_vec[b];
}

static void tensor_step(int b) {
  int pair, j, h, d, n;
  uint32_t y0, y1;
  int32_t s0, s1;
  if (cur_q[b] < 16) {
    pair = cur_q[b]++;
    j = pair * 2;
    mac_uuu(32, mha_x[b], 1, &mha_wq[j], 32, &mha_wq[j + 1], 32, &y0, &y1);
    mha_q[b][j] = y0;
    mha_q[b][j + 1] = y1;
    return;
  }
  if (cur_k[b] < 16) {
    pair = cur_k[b]++;
    j = pair * 2;
    h = j >> 4;
    d = j & 15;
    mac_uuu(32, mha_x[b], 1, &mha_wk[j], 32, &mha_wk[j + 1], 32, &y0, &y1);
    k_cache[b][h][7][d] = y0;
    k_cache[b][h][7][d + 1] = y1;
    return;
  }
  if (cur_v[b] < 16) {
    pair = cur_v[b]++;
    j = pair * 2;
    h = j >> 4;
    d = j & 15;
    mac_uuu(32, mha_x[b], 1, &mha_wv[j], 32, &mha_wv[j + 1], 32, &y0, &y1);
    v_cache[b][h][7][d] = y0;
    v_cache[b][h][7][d + 1] = y1;
    return;
  }
  if (cur_qk[b] < 8) {
    pair = cur_qk[b]++;
    h = pair >> 2;
    n = (pair & 3) * 2;
    mac_uuu(16, &mha_q[b][h * 16], 1,
            &k_cache[b][h][n][0], 1,
            &k_cache[b][h][n + 1][0], 1, &y0, &y1);
    mha_qk[b][h * 8 + n] = y0;
    mha_qk[b][h * 8 + n + 1] = y1;
    return;
  }
  if (cur_pv[b] < 16) {
    pair = cur_pv[b]++;
    j = pair * 2;
    h = j >> 4;
    d = j & 15;
    mac_suu(8, &mha_norm[b][h * 8], 1,
            &v_cache[b][h][0][d], 16,
            &v_cache[b][h][0][d + 1], 16, &s0, &s1);
    mha_attn[b][j] = s0;
    mha_attn[b][j + 1] = s1;
    return;
  }
  pair = cur_o[b]++;
  j = pair * 2;
  mac_suu(32, mha_attn[b], 1, &mha_wo[j], 32, &mha_wo[j + 1], 32, &s0, &s1);
  mha_y[b][j] = s0;
  mha_y[b][j + 1] = s1;
}
static void vector_step(int b) {
  int h = cur_vec[b]++;
  int i = 0;
  int32_t m = mha_scaled[b][h * 8];
  while (i < 8) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
    vuint32m1_t v = __riscv_vle32_v_u32m1(mha_qk[b] + h * 8 + i, vl);
    v = __riscv_vsrl_vx_u32m1(v, 2, vl);
    __riscv_vse32_v_u32m1((uint32_t *)(mha_scaled[b] + h * 8 + i), v, vl);
    i += (int)vl;
  }
  i = 0;
  m = mha_scaled[b][h * 8];
  while (i < 8) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
    vint32m1_t v = __riscv_vle32_v_i32m1(mha_scaled[b] + h * 8 + i, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(m, 1);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(v, seed, vl);
    m = __riscv_vmv_x_s_i32m1_i32(red);
    i += (int)vl;
  }
  mha_max[b][h] = m;
}
static void scalar_step(int b) {
  int h = cur_sc[b]++;
  int n;
  int32_t s = 0;
  for (n = 0; n < 8; n++) {
    mha_work[b][h * 8 + n] = (mha_scaled[b][h * 8 + n] - mha_max[b][h]) >> 0;
    s += mha_work[b][h * 8 + n];
  }
  mha_sum[b][h] = s;
  for (n = 0; n < 8; n++)
    mha_norm[b][h * 8 + n] = mha_work[b][h * 8 + n] / mha_sum[b][h];
}

static void __attribute__((noinline)) tensor_b0(void) { tensor_step(0); }
static void __attribute__((noinline)) tensor_b1(void) { tensor_step(1); }
static void __attribute__((noinline)) tensor_b2(void) { tensor_step(2); }
static void __attribute__((noinline)) tensor_b3(void) { tensor_step(3); }
static void __attribute__((noinline)) vector_b0(void) { vector_step(0); }
static void __attribute__((noinline)) vector_b1(void) { vector_step(1); }
static void __attribute__((noinline)) vector_b2(void) { vector_step(2); }
static void __attribute__((noinline)) vector_b3(void) { vector_step(3); }
static void __attribute__((noinline)) scalar_b0(void) { scalar_step(0); }
static void __attribute__((noinline)) scalar_b1(void) { scalar_step(1); }
static void __attribute__((noinline)) scalar_b2(void) { scalar_step(2); }
static void __attribute__((noinline)) scalar_b3(void) { scalar_step(3); }

static void issue_tensor(int b) {
  switch (b) {
  case 0: tensor_b0(); break;
  case 1: tensor_b1(); break;
  case 2: tensor_b2(); break;
  case 3: tensor_b3(); break;
  default: break;
  }
}
static void issue_vector(int b) {
  switch (b) {
  case 0: vector_b0(); break;
  case 1: vector_b1(); break;
  case 2: vector_b2(); break;
  case 3: vector_b3(); break;
  default: break;
  }
}
static void issue_scalar(int b) {
  switch (b) {
  case 0: scalar_b0(); break;
  case 1: scalar_b1(); break;
  case 2: scalar_b2(); break;
  case 3: scalar_b3(); break;
  default: break;
  }
}

int main(void) {
  int b, h, n, d, i, rr, guard, errors;
  uint64_t t0, t1;
  for (i = 0; i < 1024; i++) {
    mha_wq[i] = 0;
    mha_wk[i] = 0;
    mha_wv[i] = 0;
    mha_wo[i] = 0;
  }
  for (i = 0; i < 32; i++) {
    mha_wq[i * 32 + i] = 1;
    mha_wk[i * 32 + i] = 1;
    mha_wo[i * 32 + i] = 1;
  }
  for (b = 0; b < NB; b++) {
    for (i = 0; i < 32; i++)
      mha_x[b][i] = 1;
    for (h = 0; h < 2; h++) {
      for (n = 0; n < 8; n++)
        for (d = 0; d < 16; d++) {
          k_cache[b][h][n][d] = 0;
          v_cache[b][h][n][d] = 0;
        }
      for (n = 1; n < 7; n++)
        for (d = 0; d < 16; d++)
          k_cache[b][h][n][d] = 1;
      for (d = 0; d < 16; d++)
        v_cache[b][h][0][d] = 1;
    }
  }
  t0 = rd_cycles();
  rr = 0;
  for (guard = 0; guard < 20000; guard++) {
    int any = 0;
    int k;
    for (k = 0; k < NB; k++) {
      b = (rr + k) % NB;
      if (tensor_ready(b)) {
        issue_tensor(b);
        rr = (b + 1) % NB;
        any = 1;
        break;
      }
    }
    if (any)
      continue;
    for (b = 0; b < NB; b++) {
      if (vector_ready(b)) {
        issue_vector(b);
        any = 1;
        break;
      }
    }
    if (any)
      continue;
    for (b = 0; b < NB; b++) {
      if (scalar_ready(b)) {
        issue_scalar(b);
        any = 1;
        break;
      }
    }
    if (!any)
      break;
  }
  t1 = rd_cycles();
  errors = 0;
  for (b = 0; b < NB; b++) {
    for (i = 0; i < 32; i++)
      if (mha_y[b][i] != 1)
        errors++;
    if (mha_sum[b][0] != -4 || mha_sum[b][1] != -4)
      errors++;
  }
  printf("ah27_pipe y0=%d y31=%d sum0=%d errors=%d\n",
         mha_y[0][0], mha_y[0][31], mha_sum[0][0], errors);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(errors ? "ah27_pipe: FAIL\n" : "ah27_pipe: PASS\n");
  return errors ? 1 : 0;
}
