#include <stdint.h>
#include <riscv_vector.h>
#include "coral_host.h"

/* CoralNPU port of app/aihot/ah28_mla/ah28_mla.c mla_i32.
 * Same fixture and expect: S=2, D=4, Dc=2, H=1, scale_shift=1,
 * o = {66304,132096,0,0,200704,270336,0,0}.
 * The five GEMMs plus QK and PV are vtfmm.tvv, two columns per launch.
 * int32 operands are cast to fp32; this fixture stays exact in f32.
 * Max is RVV vredmax. w_shift and norm_shift stay scalar.
 * Four batches. A tensor launch is issued as soon as any batch has one.
 * Vector and scalar run only when that tensor core has no ready launch.
 */

#define NB 4
#define S 2
#define D 4
#define DC 2
#define SCALE 1

static int32_t x[NB][8];
static int32_t wdkv[8], wuk[8], wuv[8], wdq[8], wuq[8];
static int32_t ckv[NB][4], cq[NB][4];
static int32_t kk[NB][8], vv[NB][8], qq[NB][8];
static int32_t scores[NB][4];
static int32_t mxv[NB][2];
static int32_t prob[NB][4];
static int32_t outv[NB][8];
static int cur_t[NB], cur_vec[NB], cur_sc[NB];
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
static void mac2(int klen, const int32_t *a, int as,
                 const int32_t *b0, int b0s, const int32_t *b1, int b1s,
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

/* 22 tensor launches: ckv2 kk4 vv4 cq2 qq4 qk2, then pv4 after scalar. */
static int tensor_ready(int b) {
  if (cur_t[b] < 18)
    return 1;
  if (cur_t[b] < 22)
    return cur_sc[b] >= 1;
  return 0;
}
static int vector_ready(int b) {
  return cur_vec[b] < 1 && cur_t[b] >= 18;
}
static int scalar_ready(int b) {
  return cur_sc[b] < 1 && cur_vec[b] >= 1;
}

static void pair_rows(int32_t *dst, int dst_stride, const int32_t *a, int as, int klen,
                      const int32_t *b, int bstride, int col) {
  mac2(klen, a, as, b + col, bstride, b + col + 1, bstride, dst, dst + 1);
  (void)dst_stride;
}

static void tensor_step(int b) {
  int n = cur_t[b]++;
  int row, col;
  int32_t y0, y1, o0, o1;
  if (n < 2) {
    pair_rows(&ckv[b][n * DC], DC, &x[b][n * D], 1, D, wdkv, DC, 0);
    return;
  }
  n -= 2;
  if (n < 4) {
    row = n / 2;
    col = (n % 2) * 2;
    mac2(DC, &ckv[b][row * DC], 1, wuk + col, D, wuk + col + 1, D, &y0, &y1);
    kk[b][row * D + col] = y0;
    kk[b][row * D + col + 1] = y1;
    return;
  }
  n -= 4;
  if (n < 4) {
    row = n / 2;
    col = (n % 2) * 2;
    mac2(DC, &ckv[b][row * DC], 1, wuv + col, D, wuv + col + 1, D, &y0, &y1);
    vv[b][row * D + col] = y0;
    vv[b][row * D + col + 1] = y1;
    return;
  }
  n -= 4;
  if (n < 2) {
    pair_rows(&cq[b][n * DC], DC, &x[b][n * D], 1, D, wdq, DC, 0);
    return;
  }
  n -= 2;
  if (n < 4) {
    row = n / 2;
    col = (n % 2) * 2;
    mac2(DC, &cq[b][row * DC], 1, wuq + col, D, wuq + col + 1, D, &y0, &y1);
    qq[b][row * D + col] = y0;
    qq[b][row * D + col + 1] = y1;
    return;
  }
  n -= 4;
  if (n < 2) {
    mac2(D, &qq[b][n * D], 1, &kk[b][0], 1, &kk[b][D], 1, &y0, &y1);
    scores[b][n * S] = y0 >> SCALE;
    scores[b][n * S + 1] = y1 >> SCALE;
    return;
  }
  n -= 2;
  row = n / 2;
  col = (n % 2) * 2;
  mac2(S, &prob[b][row * S], 1, &vv[b][col], D, &vv[b][col + 1], D, &o0, &o1);
  outv[b][row * D + col] = o0;
  outv[b][row * D + col + 1] = o1;
}

static void vector_step(int b) {
  int i;
  cur_vec[b] = 1;
  for (i = 0; i < S; i++) {
    size_t vl = __riscv_vsetvl_e32m1(S);
    vint32m1_t v = __riscv_vle32_v_i32m1(&scores[b][i * S], vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(scores[b][i * S], 1);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(v, seed, vl);
    mxv[b][i] = __riscv_vmv_x_s_i32m1_i32(red);
  }
}
static void scalar_step(int b) {
  int i, j, sh;
  int32_t sum;
  cur_sc[b] = 1;
  for (i = 0; i < S; i++) {
    sum = 0;
    for (j = 0; j < S; j++) {
      prob[b][i * S + j] = w_shift(mxv[b][i] - scores[b][i * S + j]);
      sum += prob[b][i * S + j];
    }
    sh = norm_shift(sum);
    for (j = 0; j < S; j++)
      prob[b][i * S + j] = prob[b][i * S + j] >> sh;
  }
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
  static const int32_t expect[8] = {66304, 132096, 0, 0, 200704, 270336, 0, 0};
  static const int32_t xd[8] = {1, 0, 0, 0, 0, 1, 0, 0};
  static const int32_t wdkvd[8] = {1, 0, 0, 1, 0, 0, 0, 0};
  static const int32_t wukd[8] = {4, 0, 0, 0, 0, 2, 0, 0};
  static const int32_t wuvd[8] = {1, 2, 0, 0, 3, 4, 0, 0};
  static const int32_t wdqd[8] = {1, 0, 0, 1, 0, 0, 0, 0};
  static const int32_t wuqd[8] = {4, 0, 0, 0, 0, 4, 0, 0};
  int b, i, rr, guard, errors;
  uint64_t t0, t1;
  for (i = 0; i < 8; i++) {
    wdkv[i] = wdkvd[i];
    wuk[i] = wukd[i];
    wuv[i] = wuvd[i];
    wdq[i] = wdqd[i];
    wuq[i] = wuqd[i];
  }
  for (b = 0; b < NB; b++)
    for (i = 0; i < 8; i++)
      x[b][i] = xd[i];
  t0 = rd_cycles();
  rr = 0;
  for (guard = 0; guard < 4000; guard++) {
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
    for (i = 0; i < 8; i++)
      if (outv[b][i] != expect[i])
        errors++;
  }
  printf("mla_pipe o0=%d o1=%d o4=%d o5=%d errors=%d\n",
         outv[0][0], outv[0][1], outv[0][4], outv[0][5], errors);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(errors ? "mla_pipe: FAIL\n" : "mla_pipe: PASS\n");
  return errors ? 1 : 0;
}
