#include <stdint.h>
#include <riscv_vector.h>
#include "coral_host.h"

/* ah27_mha D=32, H=2, head_dim=16, total_kv=8, scale_shift=2.
 * Same fixture as ah27_mha.c main: identity Wq/Wk/Wo, Wv=0, x=1,
 * K tokens 1..6 = 1, V token 0 = 1. Expected y[0..31]=1, sum0=-4.
 *
 * Mapping, one tile step is a 1x2 outer product (vtfmm.tvv, tm=2, tk=1):
 *   tensor  Q,K,V,QK,PV,O   two outputs per batch
 *   vector  scale >> 2, max over 8 scores, vlmax=4 so two chunks
 *   scalar  exp placeholder (delta >> 0), sum, signed division
 * Pure-tensor 2x2 software is a different program: it does not compile this C.
 */

static uint32_t mha_x[32];
static uint32_t mha_wq[1024];
static uint32_t mha_wk[1024];
static uint32_t mha_wv[1024];
static uint32_t mha_wo[1024];
static uint32_t mha_k_cache[1024];
static uint32_t mha_v_cache[1024];
static uint32_t mha_q[32];
static uint32_t mha_qk[16];
static int32_t mha_scaled[16];
static int32_t mha_max[2];
static int32_t mha_work[16];
static int32_t mha_sum[2];
static int32_t mha_norm[16];
static int32_t mha_attn[32];
static int32_t mha_y[32];
static float ta[16] __attribute__((aligned(16)));
static float tb[16] __attribute__((aligned(16)));
static float tr[16] __attribute__((aligned(16)));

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
static void fma2(float av, float b0, float b1) {
  ta[0] = av;
  tb[0] = b0;
  tb[1] = b1;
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

static void __attribute__((noinline)) tensor_q(int batch) {
  int j = batch * 2;
  uint32_t y0, y1;
  mac_uuu(32, mha_x, 1, &mha_wq[j], 32, &mha_wq[j + 1], 32, &y0, &y1);
  mha_q[j] = y0;
  mha_q[j + 1] = y1;
}
static void __attribute__((noinline)) tensor_k(int batch) {
  int j = batch * 2;
  int h = j >> 4;
  int d = j & 15;
  uint32_t y0, y1;
  mac_uuu(32, mha_x, 1, &mha_wk[j], 32, &mha_wk[j + 1], 32, &y0, &y1);
  mha_k_cache[h * 512 + 7 * 16 + d] = y0;
  mha_k_cache[h * 512 + 7 * 16 + d + 1] = y1;
}
static void __attribute__((noinline)) tensor_v(int batch) {
  int j = batch * 2;
  int h = j >> 4;
  int d = j & 15;
  uint32_t y0, y1;
  mac_uuu(32, mha_x, 1, &mha_wv[j], 32, &mha_wv[j + 1], 32, &y0, &y1);
  mha_v_cache[h * 512 + 7 * 16 + d] = y0;
  mha_v_cache[h * 512 + 7 * 16 + d + 1] = y1;
}
static void __attribute__((noinline)) tensor_qk(int batch) {
  int h = batch >> 2;
  int n = (batch & 3) * 2;
  uint32_t y0, y1;
  mac_uuu(16, &mha_q[h * 16], 1,
          &mha_k_cache[h * 512 + n * 16], 1,
          &mha_k_cache[h * 512 + (n + 1) * 16], 1, &y0, &y1);
  mha_qk[h * 8 + n] = y0;
  mha_qk[h * 8 + n + 1] = y1;
}
static void __attribute__((noinline)) vector_scale(int head) {
  int i = 0;
  while (i < 8) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
    vuint32m1_t v = __riscv_vle32_v_u32m1(mha_qk + head * 8 + i, vl);
    v = __riscv_vsrl_vx_u32m1(v, 2, vl);
    __riscv_vse32_v_u32m1((uint32_t *)(mha_scaled + head * 8 + i), v, vl);
    i += (int)vl;
  }
}
static void __attribute__((noinline)) vector_max(int head) {
  int i = 0;
  int32_t m = mha_scaled[head * 8];
  while (i < 8) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
    vint32m1_t v = __riscv_vle32_v_i32m1(mha_scaled + head * 8 + i, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(m, 1);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(v, seed, vl);
    m = __riscv_vmv_x_s_i32m1_i32(red);
    i += (int)vl;
  }
  mha_max[head] = m;
}
static void __attribute__((noinline)) scalar_exp(int head) {
  int n;
  int32_t s = 0;
  for (n = 0; n < 8; n++) {
    int32_t delta = mha_scaled[head * 8 + n] - mha_max[head];
    mha_work[head * 8 + n] = delta >> 0;
    s += mha_work[head * 8 + n];
  }
  mha_sum[head] = s;
}
static void __attribute__((noinline)) scalar_norm(int head) {
  int n;
  for (n = 0; n < 8; n++)
    mha_norm[head * 8 + n] = mha_work[head * 8 + n] / mha_sum[head];
}
static void __attribute__((noinline)) tensor_pv(int batch) {
  int j = batch * 2;
  int h = j >> 4;
  int d = j & 15;
  int32_t y0, y1;
  mac_suu(8, &mha_norm[h * 8], 1,
          &mha_v_cache[h * 512 + d], 16,
          &mha_v_cache[h * 512 + d + 1], 16, &y0, &y1);
  mha_attn[j] = y0;
  mha_attn[j + 1] = y1;
}
static void __attribute__((noinline)) tensor_o(int batch) {
  int j = batch * 2;
  int32_t y0, y1;
  mac_suu(32, mha_attn, 1, &mha_wo[j], 32, &mha_wo[j + 1], 32, &y0, &y1);
  mha_y[j] = y0;
  mha_y[j + 1] = y1;
}

int main(void) {
  int i, h, n, d, errors;
  uint64_t t0, t1;
  for (i = 0; i < 32; i++) mha_x[i] = 1;
  for (i = 0; i < 1024; i++) {
    mha_wq[i] = 0;
    mha_wk[i] = 0;
    mha_wv[i] = 0;
    mha_wo[i] = 0;
    mha_k_cache[i] = 0;
    mha_v_cache[i] = 0;
  }
  for (i = 0; i < 32; i++) {
    mha_wq[i * 32 + i] = 1;
    mha_wk[i * 32 + i] = 1;
    mha_wo[i * 32 + i] = 1;
  }
  for (h = 0; h < 2; h++) {
    for (n = 1; n < 7; n++)
      for (d = 0; d < 16; d++)
        mha_k_cache[h * 512 + n * 16 + d] = 1;
    for (d = 0; d < 16; d++)
      mha_v_cache[h * 512 + d] = 1;
  }
  t0 = rd_cycles();
  errors = 0;
  for (n = 0; n < 4; n++) {
  for (i = 0; i < 16; i++) tensor_q(i);
  for (i = 0; i < 16; i++) tensor_k(i);
  for (i = 0; i < 16; i++) tensor_v(i);
  for (i = 0; i < 8; i++) tensor_qk(i);
  for (h = 0; h < 2; h++) vector_scale(h);
  for (h = 0; h < 2; h++) vector_max(h);
  for (h = 0; h < 2; h++) scalar_exp(h);
  for (h = 0; h < 2; h++) scalar_norm(h);
  for (i = 0; i < 16; i++) tensor_pv(i);
  for (i = 0; i < 16; i++) tensor_o(i);
  if (mha_sum[0] != -4 || mha_sum[1] != -4) errors++;
  for (i = 0; i < 32; i++)
    if (mha_y[i] != 1) errors++;
  }
  t1 = rd_cycles();
  printf("ah27_svt y0=%d y31=%d q0=%u sum0=%d qk0=%u scaled0=%d errors=%d\n",
         mha_y[0], mha_y[31], mha_q[0], mha_sum[0], mha_qk[0], mha_scaled[0], errors);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(errors ? "ah27_svt: FAIL\n" : "ah27_svt: PASS\n");
  return errors ? 1 : 0;
}
