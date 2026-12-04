#ifndef CORAL_VEC_H
#define CORAL_VEC_H
/* RVV helpers. VLEN=128, e32, m4 => 16 lanes. One in-order hart:
 * parallel work is the vector group, not a second core. */
#include <riscv_vector.h>
#include <stdint.h>
#include <string.h>

static inline uint32_t f32_bits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return u;
}

static inline int near_f(float a, float b) {
  float d, s;
  if (f32_bits(a) == f32_bits(b))
    return 1;
  d = a - b;
  s = a + b;
  if (d < 0.f) d = -d;
  if (s < 0.f) s = -s;
  return d <= 1e-3f * (1.f + s) || d <= 1e-4f;
}

#ifndef printf
int printf(const char *fmt, ...);
#endif

static inline int check_f(const char *name, const float *got, const float *exp, int n) {
  int i;
  for (i = 0; i < n; i++) {
    if (!near_f(got[i], exp[i])) {
      printf("FAIL %s i=%d got=%08x exp=%08x\n", name, i, f32_bits(got[i]), f32_bits(exp[i]));
      return 1;
    }
  }
  return 0;
}

static inline void vec_add_i32(const int32_t *a, const int32_t *b, int32_t *y, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vint32m4_t va = __riscv_vle32_v_i32m4(a + i, vl);
    vint32m4_t vb = __riscv_vle32_v_i32m4(b + i, vl);
    __riscv_vse32_v_i32m4(y + i, __riscv_vadd_vv_i32m4(va, vb, vl), vl);
    i += (int)vl;
  }
}

static inline void vec_sll_i32(const int32_t *x, int32_t *y, int n, uint32_t sh) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vint32m4_t v = __riscv_vle32_v_i32m4(x + i, vl);
    __riscv_vse32_v_i32m4(y + i, __riscv_vsll_vx_i32m4(v, sh, vl), vl);
    i += (int)vl;
  }
}

static inline void vec_add_vx_i32(const int32_t *x, int32_t bias, int32_t *y, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vint32m4_t v = __riscv_vle32_v_i32m4(x + i, vl);
    __riscv_vse32_v_i32m4(y + i, __riscv_vadd_vx_i32m4(v, bias, vl), vl);
    i += (int)vl;
  }
}

static inline void vec_scale_f32(const float *x, float *y, int n, float scale) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
    __riscv_vse32_v_f32m4(y + i, __riscv_vfmul_vf_f32m4(v, scale, vl), vl);
    i += (int)vl;
  }
}

static inline void vec_mul_f32(const float *a, const float *b, float *y, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
    vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
    __riscv_vse32_v_f32m4(y + i, __riscv_vfmul_vv_f32m4(va, vb, vl), vl);
    i += (int)vl;
  }
}

static inline float vec_sum_f32(const float *x, int n) {
  vfloat32m1_t acc = __riscv_vfmv_s_f_f32m1(0.f, 1);
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
    acc = __riscv_vfredosum_vs_f32m4_f32m1(v, acc, vl);
    i += (int)vl;
  }
  return __riscv_vfmv_f_s_f32m1_f32(acc);
}

static inline float vec_max_f32(const float *x, int n) {
  int s;
  float acc;
  /* vsetvl plus a reduction is slower than a few scalar compares. */
  if (n <= 4) {
    acc = x[0];
    for (s = 1; s < n; s++)
      if (x[s] > acc)
        acc = x[s];
    return acc;
  }
  acc = x[0];
  {
  vfloat32m1_t vacc = __riscv_vfmv_s_f_f32m1(acc, 1);
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
    vacc = __riscv_vfredmax_vs_f32m4_f32m1(v, vacc, vl);
    i += (int)vl;
  }
  return __riscv_vfmv_f_s_f32m1_f32(vacc);
  }
}

static inline float vec_dot_f32(const float *a, const float *b, int n) {
  vfloat32m1_t acc = __riscv_vfmv_s_f_f32m1(0.f, 1);
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
    vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
    vfloat32m4_t p = __riscv_vfmul_vv_f32m4(va, vb, vl);
    acc = __riscv_vfredosum_vs_f32m4_f32m1(p, acc, vl);
    i += (int)vl;
  }
  return __riscv_vfmv_f_s_f32m1_f32(acc);
}

static inline uint32_t vec_dot_u32(const uint32_t *a, const uint32_t *b, int n) {
  int s;
  uint32_t sacc;
  if (n <= 4) {
    sacc = 0;
    for (s = 0; s < n; s++)
      sacc += a[s] * b[s];
    return sacc;
  }
  vuint32m1_t acc = __riscv_vmv_s_x_u32m1(0, 1);
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vuint32m1_t va = __riscv_vle32_v_u32m1(a + i, vl);
    vuint32m1_t vb = __riscv_vle32_v_u32m1(b + i, vl);
    vuint32m1_t p = __riscv_vmul_vv_u32m1(va, vb, vl);
    acc = __riscv_vredsum_vs_u32m1_u32m1(p, acc, vl);
    i += (int)vl;
  }
  return __riscv_vmv_x_s_u32m1_u32(acc);
}

/* C[m, n] = A[m, k] * B[k, n]. One row of B is contiguous, so each
 * k-step issues vl MACs. K order matches a left-to-right dot per column. */
static inline void gemm_nn_f32(int M, int N, int K, const float *A, int lda,
                               const float *B, int ldb, float *C, int ldc) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    j = 0;
    while (j < N) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(N - j));
      vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.f, vl);
      for (k = 0; k < K; k++) {
        vfloat32m4_t b = __riscv_vle32_v_f32m4(B + (size_t)k * ldb + j, vl);
        acc = __riscv_vfmacc_vf_f32m4(acc, A[(size_t)i * lda + k], b, vl);
      }
      __riscv_vse32_v_f32m4(C + (size_t)i * ldc + j, acc, vl);
      j += (int)vl;
    }
  }
}

/* sum_k A[i,k] * B[j,k], both rows contiguous. Parallelism is the K lanes. */
static inline void gemm_nt_f32(int M, int N, int K, const float *A, int lda,
                               const float *B, int ldb, float *C, int ldc) {
  int i, j;
  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++) {
      C[(size_t)i * ldc + j] = vec_dot_f32(A + (size_t)i * lda, B + (size_t)j * ldb, K);
    }
  }
}

static inline void row_copy_f32(const float *src, float *dst, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src + i, vl);
    __riscv_vse32_v_f32m4(dst + i, v, vl);
    i += (int)vl;
  }
}

static inline void row_add_f32(float *dst, const float *src, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
    vfloat32m4_t d = __riscv_vle32_v_f32m4(dst + i, vl);
    vfloat32m4_t s = __riscv_vle32_v_f32m4(src + i, vl);
    __riscv_vse32_v_f32m4(dst + i, __riscv_vfadd_vv_f32m4(d, s, vl), vl);
    i += (int)vl;
  }
}

#endif
