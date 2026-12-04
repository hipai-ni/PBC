#include "coral_host.h"
#include "coral_vec.h"

void attention_lite_u_validate(const uint32_t q[4], const uint32_t *k, uint32_t *logits,
                               int32_t *scaled_score, int32_t *max_score, int32_t *score_work,
                               int32_t *sum, int32_t active_n) {
  int32_t n;
  max_score[0] = 0;
  for (n = 0; n < active_n; n++) {
    uint32_t acc = vec_dot_u32(q, k + n * 4, 4);
    logits[n] = acc;
    scaled_score[n] = (int32_t)(acc >> 1);
    if (n == 0 || scaled_score[n] > max_score[0])
      max_score[0] = scaled_score[n];
  }
  sum[0] = 0;
  for (n = 0; n < active_n; n++) {
    int32_t delta = scaled_score[n] - max_score[0];
    score_work[n] = delta >> 0;
    sum[0] += score_work[n];
  }
}

void attention_lite_tensor_validate(const int32_t *normalized, const uint32_t *v, uint32_t *partial,
                                    uint32_t *out, int32_t active_n) {
  int32_t n, window, d, k;
  for (k = 0; k < 4; k++) {
    uint32_t acc = 0;
    for (n = 0; n < active_n; n++)
      acc += v[n * 4 + k] * (uint32_t)normalized[n];
    out[k] = acc;
  }
  for (window = 0; window < active_n / 4; window++) {
    for (d = 0; d < 4; d++) {
      uint32_t accs = 0;
      for (n = 0; n < 4; n++) {
        int idx = window * 4 + n;
        accs += (uint32_t)normalized[idx] * v[idx * 4 + d];
      }
      partial[window * 4 + d] = accs;
    }
  }
}

int main(void) {
  uint32_t q[4] = {3, 0, 0, 0};
  uint32_t k[8] = {3, 0, 0, 0, 1, 0, 0, 0};
  uint32_t v[8] = {0, 0, 0, 0, 5, 6, 7, 8};
  uint32_t logits[2], partial[4], out[4];
  int32_t scaled[2], score_work[2], normalized[2];
  int32_t max_score, sum;
  uint64_t t0, t1;
  int i, fail = 0;
  t0 = rd_cycles();
  attention_lite_u_validate(q, k, logits, scaled, &max_score, score_work, &sum, 2);
  for (i = 0; i < 2; i++)
    normalized[i] = score_work[i] / sum;
  attention_lite_tensor_validate(normalized, v, partial, out, 2);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (out[0] != 5 || out[1] != 6 || out[2] != 7 || out[3] != 8)
    fail = 1;
  printf(fail ? "FAIL ah25_attn\n" : "PASS ah25_attn\n");
  return fail;
}
