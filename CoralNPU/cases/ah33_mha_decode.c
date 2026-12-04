#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

enum { DM = 32, HEADS = 2, KV = 32, HD = 16, KVLEN = 7, TOT = 8 };

static float X[DM], Y[DM], YREF[DM];
static float WQ[DM * DM], WK[DM * DM], WV[DM * DM], WO[DM * DM];
static float KC[HEADS * KV * HD], VC[HEADS * KV * HD];
static float KR[HEADS * KV * HD], VR[HEADS * KV * HD];
static float Qb[DM], ATTN[DM], KT[DM], VT[DM], SC[TOT];

static void project_one(const float *x, const float *w, float *y, int vec) {
  int j, i;
  if (vec) {
    gemm_nn_f32(1, DM, DM, x, DM, w, DM, y, DM);
    return;
  }
  for (j = 0; j < DM; j++) {
    float acc = 0.f;
    for (i = 0; i < DM; i++)
      acc += x[i] * w[i * DM + j];
    y[j] = acc;
  }
}

static void decode_body(const float *q, float *kc, float *vc, float *y, int vec) {
  int h, n, d, j;
  for (j = 0; j < DM; j++) {
    int ci = ((j / HD) * KV + KVLEN) * HD + (j % HD);
    kc[ci] = KT[j];
    vc[ci] = VT[j];
  }
  for (h = 0; h < HEADS; h++) {
    float max_score = -INFINITY, sum = 0.f;
    for (n = 0; n < TOT; n++) {
      const float *qr = q + h * HD;
      const float *kr = kc + (h * KV + n) * HD;
      float dot;
      if (vec)
        dot = vec_dot_f32(qr, kr, HD);
      else {
        dot = 0.f;
        for (d = 0; d < HD; d++)
          dot += qr[d] * kr[d];
      }
      SC[n] = dot * 0.25f;
      if (SC[n] > max_score)
        max_score = SC[n];
    }
    for (n = 0; n < TOT; n++) {
      SC[n] = expf(SC[n] - max_score);
      sum += SC[n];
    }
    for (n = 0; n < TOT; n++)
      SC[n] /= sum;
    if (vec) {
      gemm_nn_f32(1, HD, TOT, SC, TOT, vc + (h * KV) * HD, HD, ATTN + h * HD, HD);
    } else {
      for (d = 0; d < HD; d++) {
        float acc = 0.f;
        for (n = 0; n < TOT; n++)
          acc += SC[n] * vc[(h * KV + n) * HD + d];
        ATTN[h * HD + d] = acc;
      }
    }
  }
  project_one(ATTN, WO, y, vec);
}

int main(void) {
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < DM; i++)
    X[i] = (float)(i % 19 - 9) * 0.0625f;
  for (i = 0; i < DM * DM; i++) {
    WQ[i] = (float)(i % 7 - 3) * 0.03125f;
    WK[i] = (float)(i % 11 - 5) * 0.03125f;
    WV[i] = (float)(i % 13 - 6) * 0.03125f;
    WO[i] = (float)(i % 5 - 2) * 0.03125f;
  }
  for (i = 0; i < HEADS * KV * HD; i++) {
    KC[i] = KR[i] = (float)(i % 17 - 8) * 0.0625f;
    VC[i] = VR[i] = (float)(i % 23 - 11) * 0.0625f;
  }
  project_one(X, WQ, Qb, 0);
  project_one(X, WK, KT, 0);
  project_one(X, WV, VT, 0);
  decode_body(Qb, KR, VR, YREF, 0);
  t0 = rd_cycles();
  project_one(X, WQ, Qb, 1);
  project_one(X, WK, KT, 1);
  project_one(X, WV, VT, 1);
  decode_body(Qb, KC, VC, Y, 1);
  t1 = rd_cycles();
  fail = check_f("ah33_mha_decode", Y, YREF, DM);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah33_mha_decode\n" : "PASS ah33_mha_decode\n");
  return fail;
}
