#ifndef CORAL_VME_H
#define CORAL_VME_H
#include <stdint.h>

/* fp32 vtfmm.tvv, VLEN=128, one 16x16 tile, tk=1.
 * One instruction is the outer product of up to 16 A values and 16 B values.
 * A[i,k] lives at A[i * a_i + k * a_k]. B[k,j] lives at B[k * b_k + j * b_j].
 * M and N must be in 1..16.
 */

static inline __attribute__((always_inline)) void vme_msetmtype(uint32_t mtype, uint32_t vtype) {
  register uint32_t a0_arg asm("a0") = mtype;
  register uint32_t a1_arg asm("a1") = vtype;
  asm volatile(".insn r 0b1010111, 0b111, 0b1000010, x0, a0, a1" :: "r"(a0_arg), "r"(a1_arg));
}

static inline __attribute__((always_inline)) void vme_msettn(uint32_t avl) {
  register uint32_t a0_arg asm("a0") = avl;
  register uint32_t t0_out asm("t0");
  asm volatile(".insn r 0b1010111, 0b111, 0b1000100, t0, a0, x0" : "=r"(t0_out) : "r"(a0_arg));
}

static inline uint32_t vme_mtype(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return ((tm & 0x3fffu) << 10) | ((tk & 7u) << 5) | (mtwiden & 3u);
}

static void vme_outer(int M, int N, int K,
                      const float *A, int a_i, int a_k,
                      const float *B, int b_k, int b_j,
                      float *C, int ldc) {
  float av[16], bv[16], row[16];
  int i, j, k;
  /* A column is contiguous when a_i == 1. B row is contiguous when b_j == 1. */
  const int a_contig = (a_i == 1);
  const int b_contig = (b_j == 1);
  vme_msetmtype(vme_mtype((uint32_t)M, 1, 1), 0xD2u);
  vme_msettn(16);
  asm volatile(".word 0x43e06057" ::: "memory");
  for (k = 0; k < K; k++) {
    const float *asrc;
    const float *bsrc;
    if (a_contig) {
      asrc = A + (size_t)k * a_k;
    } else {
      for (i = 0; i < M; i++)
        av[i] = A[(size_t)i * a_i + (size_t)k * a_k];
      asrc = av;
    }
    if (b_contig) {
      bsrc = B + (size_t)k * b_k;
    } else {
      for (j = 0; j < N; j++)
        bv[j] = B[(size_t)k * b_k + (size_t)j * b_j];
      bsrc = bv;
    }
    vme_msettn((uint32_t)M);
    asm volatile("vle32.v v8, (%0)" :: "r"(asrc) : "v8", "v9", "v10", "v11", "memory");
    vme_msettn((uint32_t)N);
    asm volatile("vle32.v v16, (%0)" :: "r"(bsrc) : "v16", "v17", "v18", "v19", "memory");
    asm volatile(".word 0xf2881077" ::: "memory");
  }
  vme_msetmtype(vme_mtype(16, 1, 1), 0xD2u);
  vme_msettn(16);
  for (i = 0; i < M; i++) {
    register uint32_t a0_arg asm("a0") = (uint32_t)i;
    asm volatile(".word 0x43f56257" :: "r"(a0_arg) : "v4", "v5", "v6", "v7", "memory");
    asm volatile("vse32.v v4, (%0)" :: "r"(row) : "memory");
    for (j = 0; j < N; j++)
      C[(size_t)i * ldc + j] = row[j];
  }
}
#endif
