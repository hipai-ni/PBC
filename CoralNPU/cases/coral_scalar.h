#ifndef CORAL_VEC_H
#define CORAL_VEC_H
/* Scalar bodies of the coral_vec.h helpers.
 * Staged as coral_vec.h for the scalar core. No RVV, no Zvt.
 * Pair with -fno-tree-vectorize: -O1 otherwise emits vsetvli. */
#include <stddef.h>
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
  int i;
  for (i = 0; i < n; i++) y[i] = a[i] + b[i];
}

static inline void vec_sll_i32(const int32_t *x, int32_t *y, int n, uint32_t sh) {
  int i;
  for (i = 0; i < n; i++) y[i] = (int32_t)((uint32_t)x[i] << sh);
}

static inline void vec_add_vx_i32(const int32_t *x, int32_t bias, int32_t *y, int n) {
  int i;
  for (i = 0; i < n; i++) y[i] = x[i] + bias;
}

static inline void vec_scale_f32(const float *x, float *y, int n, float scale) {
  int i;
  for (i = 0; i < n; i++) y[i] = x[i] * scale;
}

static inline void vec_mul_f32(const float *a, const float *b, float *y, int n) {
  int i;
  for (i = 0; i < n; i++) y[i] = a[i] * b[i];
}

static inline float vec_sum_f32(const float *x, int n) {
  float acc = 0.f;
  int i;
  for (i = 0; i < n; i++) acc += x[i];
  return acc;
}

static inline float vec_max_f32(const float *x, int n) {
  float acc = x[0];
  int i;
  for (i = 1; i < n; i++) if (x[i] > acc) acc = x[i];
  return acc;
}

static inline float vec_dot_f32(const float *a, const float *b, int n) {
  float acc = 0.f;
  int i;
  for (i = 0; i < n; i++) acc += a[i] * b[i];
  return acc;
}

static inline uint32_t vec_dot_u32(const uint32_t *a, const uint32_t *b, int n) {
  uint32_t acc = 0;
  int i;
  for (i = 0; i < n; i++) acc += a[i] * b[i];
  return acc;
}

static inline void gemm_nn_f32(int M, int N, int K, const float *A, int lda,
                               const float *B, int ldb, float *C, int ldc) {
  int i, j, k;
  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++) {
      float acc = 0.f;
      for (k = 0; k < K; k++)
        acc += A[(size_t)i * lda + k] * B[(size_t)k * ldb + j];
      C[(size_t)i * ldc + j] = acc;
    }
  }
}

static inline void gemm_nt_f32(int M, int N, int K, const float *A, int lda,
                               const float *B, int ldb, float *C, int ldc) {
  int i, j;
  for (i = 0; i < M; i++) {
    for (j = 0; j < N; j++)
      C[(size_t)i * ldc + j] = vec_dot_f32(A + (size_t)i * lda, B + (size_t)j * ldb, K);
  }
}

static inline void row_copy_f32(const float *src, float *dst, int n) {
  int i;
  for (i = 0; i < n; i++) dst[i] = src[i];
}

static inline void row_add_f32(float *dst, const float *src, int n) {
  int i;
  for (i = 0; i < n; i++) dst[i] += src[i];
}

#endif
