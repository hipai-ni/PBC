#include "coral_host.h"
#include "coral_vec.h"
#include <math.h>

enum { SEQ = 8, DM = 32, HEADS = 2, KV = 32, HD = 16 };

static float X[SEQ * DM], Y[SEQ * DM], YREF[SEQ * DM];
static float WQ[DM * DM], WK[DM * DM], WV[DM * DM], WO[DM * DM];
static float KC[HEADS * KV * HD], VC[HEADS * KV * HD];
static float KR[HEADS * KV * HD], VR[HEADS * KV * HD];
static float Qb[SEQ * DM], ATTN[SEQ * DM], KT[SEQ * DM], VT[SEQ * DM];
static float SC[SEQ];

static void scatter(const float *src, float *cache) {
  int m, j;
  for (m = 0; m < SEQ; m++) {
    for (j = 0; j < DM; j++) {
      int ci = ((j / HD) * KV + m) * HD + (j % HD);
      cache[ci] = src[m * DM + j];
    }
  }
}

static void project_ref(const float *x, const float *w, float *y) {
  int m, j, i;
  for (m = 0; m < SEQ; m++) {
    for (j = 0; j < DM; j++) {
      float acc = 0.f;
      for (i = 0; i < DM; i++)
        acc += x[m * DM + i] * w[i * DM + j];
      y[m * DM + j] = acc;
    }
  }
}

static void prefill_body(const float *q, const float *kc, const float *vc, float *attn, float *y, int vec) {
  int m, h, n, d;
  for (m = 0; m < SEQ; m++) {
    for (h = 0; h < HEADS; h++) {
      float max_score = -INFINITY, sum = 0.f;
      for (n = 0; n <= m; n++) {
        float dot;
        const float *qr = q + m * DM + h * HD;
        const float *kr = kc + (h * KV + n) * HD;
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
      for (n = 0; n <= m; n++) {
        SC[n] = expf(SC[n] - max_score);
        sum += SC[n];
      }
      for (n = 0; n <= m; n++)
        SC[n] /= sum;
      if (vec) {
        gemm_nn_f32(1, HD, m + 1, SC, m + 1, vc + (h * KV) * HD, HD,
                    attn + m * DM + h * HD, HD);
      } else {
        for (d = 0; d < HD; d++) {
          float acc = 0.f;
          for (n = 0; n <= m; n++)
            acc += SC[n] * vc[(h * KV + n) * HD + d];
          attn[m * DM + h * HD + d] = acc;
        }
      }
    }
  }
  if (vec)
    gemm_nn_f32(SEQ, DM, DM, attn, DM, WO, DM, y, DM);
  else
    project_ref(attn, WO, y);
}

int main(void) {
  int i, fail;
  uint64_t t0, t1;
  for (i = 0; i < SEQ * DM; i++)
    X[i] = (float)(i % 19 - 9) * 0.0625f;
  for (i = 0; i < DM * DM; i++) {
    WQ[i] = (float)(i % 7 - 3) * 0.03125f;
    WK[i] = (float)(i % 11 - 5) * 0.03125f;
    WV[i] = (float)(i % 13 - 6) * 0.03125f;
    WO[i] = (float)(i % 5 - 2) * 0.03125f;
  }
  for (i = 0; i < HEADS * KV * HD; i++)
    KC[i] = VC[i] = KR[i] = VR[i] = 0.f;
  project_ref(X, WQ, Qb);
  project_ref(X, WK, KT);
  project_ref(X, WV, VT);
  scatter(KT, KR);
  scatter(VT, VR);
  prefill_body(Qb, KR, VR, ATTN, YREF, 0);

  t0 = rd_cycles();
  gemm_nn_f32(SEQ, DM, DM, X, DM, WQ, DM, Qb, DM);
  gemm_nn_f32(SEQ, DM, DM, X, DM, WK, DM, KT, DM);
  gemm_nn_f32(SEQ, DM, DM, X, DM, WV, DM, VT, DM);
  scatter(KT, KC);
  scatter(VT, VC);
  prefill_body(Qb, KC, VC, ATTN, Y, 1);
  t1 = rd_cycles();
  fail = check_f("ah27_mha_prefill", Y, YREF, SEQ * DM);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah27_mha_prefill\n" : "PASS ah27_mha_prefill\n");
  return fail;
}
